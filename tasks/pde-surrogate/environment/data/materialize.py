"""Materialize the training, validation and held-out views for PDE Surrogate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

DATA = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(path, url, expected):
    if not path.is_file():
        partial = path.with_suffix(path.suffix + ".partial")
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "3",
                        "--continue-at", "-", "--output", str(partial), url], check=True)
        if digest(partial) != expected:
            raise ValueError(f"incorrect source checksum for {path.name}")
        partial.rename(path)
    if digest(path) != expected:
        raise ValueError(f"incorrect source checksum for {path.name}")


def acquire_measurements(root, profiles, workers):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    mdck = profiles["fisher-mdck"]
    kdv = profiles["kdv-ntnu-solitary-wave"]
    frap = profiles["diffusion-frap"]
    requests = [
        (root / "fisher-csv.zip", mdck["source"] + "/files/csv_data.zip?download=1", mdck["archive_sha256"]),
        (root / "ntnu-processed.zip", kdv["source_download"], kdv["archive_sha256"]),
    ]
    requests.extend((root / run["name"], run["file_download"], run["sha256"])
                    for run in profiles["kolmogorov-schatz-piv"]["runs"].values())
    with ThreadPoolExecutor(min(4, workers)) as pool:
        tuple(pool.map(lambda args: download(*args), requests))
    samples = root / "frap" / "cheng-frap-samples"
    frames = {f"{pair['well']}_{name}.tif": sha
              for pair in frap["source_pairs"].values() for name, sha in pair["sha256"].items()}
    if any(not (samples / name).is_file() for name in frames):
        subprocess.run([sys.executable, str(DATA / "fetch_cheng_frap.py"), str(root / "frap")], check=True)
    for name, sha in frames.items():
        if digest(samples / name) != sha:
            raise ValueError(f"incorrect FRAP source checksum for {name}")


def mailbox(root):
    for name in ("inbox", "responses"):
        (root / name).mkdir(parents=True, exist_ok=True)
    (root / "responses" / "enabled").write_text("Five validation requests per run.\n")


def materialize(args, root, training, heldout, build_training, build_evaluation):
    from fetch_sources import fetch
    from prepare_evaluation import prepare
    from prepare_training import prepare as prepare_training, verify as verify_training

    if any(char.isspace() for char in str(root)):
        raise ValueError("runner mount paths must not contain whitespace")
    source_cache = args.cache or root / "upstream-cache"
    measurements = args.measurements or root / "measurements"
    training_lock = json.loads((DATA / "training.lock.json").read_text())
    evaluation_lock = json.loads((DATA / "evaluation.lock.json").read_text())
    locks = []
    if build_training and not training.exists():
        locks.append(training_lock)
    if build_evaluation and not heldout.exists():
        locks.append(evaluation_lock)
    needed = {(entry["source"], entry["file"]): entry for lock in locks for entry in lock["files"]}
    missing = [row for key, row in needed.items() if not (source_cache / key[0] / key[1]).is_file()]
    with ThreadPoolExecutor(args.workers) as pool:
        tuple(pool.map(lambda row: fetch(source_cache, row), sorted(missing, key=lambda row: -row["bytes"])))
    if build_training:
        if not training.exists():
            prepare_training(source_cache, training, workers=args.workers)
        verify_training(training, workers=args.workers)
    if build_evaluation:
        destinations = {"validation": root / "validation", "test": heldout, "test_long": root / "test_long"}
        if not all(path.exists() for path in destinations.values()):
            acquire_measurements(measurements, evaluation_lock["experimental"], args.workers)
        prepare(source_cache, measurements, destinations, args.workers)
    feedback = root / "feedback"
    mailbox(feedback)
    if build_evaluation and training.is_dir():
        write_environment(root / "runner.env", training, heldout, feedback)


def write_environment(path, training, heldout, feedback):
    mounts = {"TASK_DATA_DIR": training, "TASK_PRIVATE_DIR": heldout,
              "TASK_FEEDBACK_INBOX": feedback / "inbox", "TASK_FEEDBACK_RESPONSES": feedback / "responses"}
    path.write_text("".join(f"{key}={value}\n" for key, value in mounts.items()))


def runner_python(root):
    """Use pinned operator dependencies inside the repository runner's preparation image."""
    venv = root / ".operator-venv"
    if Path(sys.prefix).resolve() == venv.resolve():
        return
    python = venv / "bin" / "python"
    receipt = venv / "pde-surrogate-requirements.sha256"
    pins = hashlib.sha256((DATA / "requirements.txt").read_bytes()
                          + (DATA.parent / "runtime" / "requirements.txt").read_bytes()).hexdigest()
    if not python.is_file():
        subprocess.run(["uv", "venv", str(venv)], check=True)
    if not receipt.is_file() or receipt.read_text() != pins:
        subprocess.run(["uv", "pip", "install", "--python", str(python), "-r", str(DATA / "requirements.txt")],
                       check=True)
        receipt.write_text(pins)
    os.execv(python, [str(python), *sys.argv])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="absolute operator data root")
    p.add_argument("--cache", type=Path, help="reuse an existing public simulation source cache")
    p.add_argument("--measurements", type=Path, help="reuse existing pinned measurement archives")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--from-release", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--subtree", choices=("train",), help=argparse.SUPPRESS)
    p.add_argument("--pools", help=argparse.SUPPRESS)
    p.add_argument("--manifest", help=argparse.SUPPRESS)
    p.add_argument("--sources", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    target = args.output.resolve()
    if args.from_release or args.pools or args.manifest:
        root = target.parent
        runner_python(root)
        training_view = bool(args.subtree or args.pools)
        materialize(args, root, root / "agent", root / "verifier" if training_view else target,
                    training_view, not training_view)
    else:
        target.mkdir(mode=0o700, parents=True, exist_ok=True)
        materialize(args, target, target / "agent", target / "verifier", True, True)


if __name__ == "__main__":
    main()
