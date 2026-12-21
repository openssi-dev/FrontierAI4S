"""Score a sealed PDE rollout package in the independent Linux verifier."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile

import h5py
import numpy as np

import isolation

ENVIRONMENT = Path(__file__).resolve().parents[1] / "environment"
if not ENVIRONMENT.is_dir():
    ENVIRONMENT = Path("/opt/pde-surrogate")
sys.path.insert(0, str(ENVIRONMENT / "evaluation"))
from dataset import LOCK, role_manifest, validate_simulation
from experimental import CONTRACT, ROLES, stage as stage_experimental
from files import hash_file, read_json, write_json
import score as canonical

CORPUS_LOCK = ENVIRONMENT / "data" / "training.lock.json"


def eligible(model):
    if (not isinstance(model, dict) or model.get("contract") != CONTRACT or model.get("context_frames") != 4
            or model.get("pretrained_assets") != [] or model.get("parameter_updates") != "none"):
        raise ValueError("requires a frozen scratch-trained v1 inference package")
    method = model.get("method")
    if method not in ("control", "learned", "solver", "hybrid"):
        raise ValueError("method declaration is required")
    sources = [] if method in ("control", "solver") else ["original_train"]
    if model.get("sources_used") != sources:
        raise ValueError("only the canonical simulation training pool is eligible")
    if sources and model.get("training_lock_sha256") != hash_file(CORPUS_LOCK):
        raise ValueError("model is missing the canonical training fingerprint")


MAX_PACKAGE_BYTES = 2 << 30


def seal(src, dest):
    """Copy ordinary files into an operator-owned snapshot and return a content identity."""
    if not src.is_dir() or src.is_symlink():
        raise ValueError("submission must be a real directory")
    dest.mkdir()
    identity = hashlib.sha256()
    n_bytes = 0
    n_entries = 0

    def copy_tree(directory_fd, prefix):
        nonlocal n_bytes, n_entries
        for name in sorted(os.listdir(directory_fd)):
            n_entries += 1
            if n_entries > 20000 or len(prefix.parts) > 30:
                raise ValueError("submission file count or depth exceeds limit")
            relative = prefix / name
            target = dest / relative
            info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                child = os.open(name, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory_fd)
                try:
                    target.mkdir()
                    copy_tree(child, relative)
                finally:
                    os.close(child)
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("links and special files are forbidden in the submission")
            n_bytes += info.st_size
            if n_bytes > MAX_PACKAGE_BYTES:
                raise ValueError("submission exceeds size limit")
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
            with os.fdopen(fd, "rb") as fin, target.open("xb") as fout:
                opened = os.fstat(fin.fileno())
                if (not stat.S_ISREG(opened.st_mode) or opened.st_size != info.st_size
                        or opened.st_ino != info.st_ino or opened.st_dev != info.st_dev):
                    raise ValueError("submission changed during snapshot")
                item = hashlib.sha256()
                remaining = info.st_size
                while remaining:
                    chunk = fin.read(min(remaining, 1 << 20))
                    if not chunk:
                        raise ValueError("submission changed during snapshot")
                    item.update(chunk)
                    fout.write(chunk)
                    remaining -= len(chunk)
                if fin.read(1) or os.fstat(fin.fileno()).st_mtime_ns != info.st_mtime_ns:
                    raise ValueError("submission changed during snapshot")
            mode = stat.S_IMODE(info.st_mode) & 0o111
            target.chmod(0o444 | mode)
            identity.update(os.fsencode(relative.as_posix()) + b"\0" + bytes([mode]) + item.digest())

    fd = os.open(src, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        copy_tree(fd, Path())
    finally:
        os.close(fd)
    if not (dest / "infer.sh").is_file() or not (dest / "README.md").is_file():
        raise ValueError("missing package entrypoint or documentation")
    model = json.loads((dest / "model_manifest.json").read_text())
    eligible(model)
    return identity.hexdigest()

def run_call(package, inp, output, home, log, timeout, protected):
    home.mkdir(mode=0o700)
    output.mkdir()
    env = {
        "PATH": str(Path(sys.executable).parent) + ":/usr/local/bin:/usr/bin:/bin",
        "HOME": str(home), "TMPDIR": str(home), "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "2", "HF_HUB_OFFLINE": "1", "PIP_NO_INDEX": "1",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    }
    if sys.platform != "linux":
        raise RuntimeError("use the Linux verifier Docker image")
    mode = isolation.select_mode()
    if mode == "subprocess":
        raise RuntimeError("required Linux sandbox is unavailable")
    if mode != "bwrap" or isolation.unshare_flags() != isolation.UNSHARE_ALL:
        if {p.name for p in Path("/sys/class/net").iterdir()} != {"lo"}:
            raise RuntimeError("offline container namespace required for verifier fallback")
    if mode == "uid":
        reachable = [path.name for path in protected if isolation.runner_can_reach(path)]
        if reachable:
            raise RuntimeError(f"protected verifier directories reachable by inference UID: {reachable}")
    return isolation.run_isolated(package, inp, output, timeout, log, mode=mode, fallback_env=env,
                                  protect=protected)


def disjoint_batches(index, provenance):
    """Batch at most one window per recording so a later context cannot aid an earlier forecast."""
    groups = {}
    for item in index:
        lineage = provenance[item["case_id"]]
        parent = lineage.get("scenario", item.get("dataset")), lineage["recording"]
        groups.setdefault(parent, []).append(item)
    return [[group[i] for group in groups.values() if i < len(group)]
            for i in range(max(map(len, groups.values())))]


def stage_batch(source, target, cases):
    (target / "cases").mkdir(parents=True)
    for row in cases:
        name = row["case_id"] + ".h5"
        shutil.copyfile(source / "cases" / name, target / "cases" / name)
    contract = json.loads((source / "index.json").read_text())["contract"]
    write_json(target / "index.json", {"contract": contract, "cases": cases})

class InvalidSubmission(ValueError):
    """The candidate cannot be admitted to the rollout contract."""


def observed_metrics(pred, target, mask):
    """Apply the canonical spatial reductions on the observed support."""
    if mask.ndim == 3:
        mask = mask[:, None]
    valid = np.broadcast_to(mask, target.shape)
    counts = valid.sum(axis=(2, 3))
    if (counts < 2).any():
        raise ValueError("unbiased spatial variance requires two valid observations per channel and lead")
    centered = target - (np.where(valid, target, 0).sum(axis=(2, 3)) / counts)[:, :, None, None]
    var = np.where(valid, centered ** 2, 0).sum(axis=(2, 3)) / (counts - 1)
    error = np.where(valid, (pred - target) ** 2, 0)
    mse = error.sum(axis=(2, 3)) / counts
    vrmse = np.minimum(np.sqrt(mse / (var + canonical.EPS)), canonical.VRMSE_MAX)
    joint_counts = counts.sum(axis=1)
    joint_mse = error.sum(axis=(1, 2, 3)) / joint_counts
    energy = np.where(valid, target ** 2, 0).sum(axis=(1, 2, 3)) / joint_counts
    joint = np.minimum(np.sqrt(joint_mse / (energy + canonical.EPS)), canonical.VRMSE_MAX)
    return vrmse, joint


def stage(root, inputs, truth, role):
    manifest = role_manifest(root, role)
    sim, cases = validate_simulation(root, manifest)
    for path in (inputs, truth):
        path.mkdir(mode=0o700)
        (path / "cases").mkdir()
    rows = list(cases)
    lineage = {}
    for row in manifest["simulation_cases"]:
        cid = row["case_id"]
        for kind, target in (("input", inputs), ("truth", truth)):
            name = cid + ".h5"
            (target / "cases" / name).symlink_to(sim.resolve() / kind / "cases" / name)
        lineage[cid] = {"scenario": row["dataset"], "origin": "numerical",
                        "recording": f"{row['source']}/{row['file']}/{row['trajectory']}"}
    source = root / "experiment"
    registry = read_json(LOCK)["experimental"]
    with tempfile.TemporaryDirectory(dir=inputs.parent) as scratch:
        staging = Path(scratch)
        x, y = staging / "input", staging / "truth"
        staged = {r["case_id"]: r for r in stage_experimental(source, x, y, role, registry)}
        # Experimental window IDs stay opaque. Use frozen acquisition order for scoring.
        source_lineage = read_json(y / "provenance.json")
        for cid, record in source_lineage.items():
            if cid in lineage:
                raise ValueError("duplicate simulation or experimental case identity")
            row = staged[cid]
            dataset = row["original_dataset"]
            x_case, y_case = (folder / "cases" / (cid + ".h5") for folder in (x, y))
            with h5py.File(x_case, "r+") as inp, h5py.File(y_case, "r+") as out:
                inp.attrs["observation_scenario"] = row["dataset"]
                inp.attrs["dataset"] = dataset
                for name in ("fields", "dataset", "field_scheme"):
                    out.attrs[name] = inp.attrs[name]
                valid = out["target_valid"][()]
                if (valid.sum(axis=(-1, -2)) < 2).any():
                    raise ValueError(f"{dataset}: insufficient observed target support")
            x_case.rename(inputs / "cases" / x_case.name)
            y_case.rename(truth / "cases" / y_case.name)
            rows.append({**row, "dataset": dataset, "observation_scenario": row["dataset"]})
            lineage[cid] = record
    write_json(inputs / "index.json", {"contract": CONTRACT, "cases": rows})
    write_json(truth / "provenance.json", lineage)
    return rows


def diagnostic(datasets):
    grouped = defaultdict(list)
    for key, result in sorted(datasets.items()):
        group = key.split("/", 1)[0] if key.startswith(("ape2d/", "pdearena/")) else key
        grouped[group].append(result["vrmse"])
    groups = {key: canonical.reward_from_vrmse(float(np.mean(values))) for key, values in grouped.items()}
    return {"score": float(np.mean(list(groups.values()))), "group_scores": groups,
            "n_cases": sum(v["n_cases"] for v in datasets.values())}


def score(inputs, truth, paths, role):
    report = canonical.score(inputs, truth, None, case_outputs=paths, observed_metrics=observed_metrics)
    datasets = report["datasets"]
    lock = read_json(LOCK)
    simulation, experiment = (lock["coverage"][source] for source in ("simulation", "experiment"))
    families_by_dataset = simulation | experiment
    locked_role = lock["roles"][role]
    expected = locked_role["dataset_counts"] | locked_role["experimental_counts"]
    if ({k: d["n_cases"] for k, d in datasets.items()} != expected
            or set(datasets) != set(families_by_dataset)
            or set(report["groups"]) != {"ape2d", "pdearena", "well/active_matter",
                                         "well/turbulent_radiative_layer_2D"}):
        raise ValueError("official scorer requires the full canonical 12-family profile")
    families = defaultdict(list)
    for dataset, stats in datasets.items():
        families[families_by_dataset[dataset]].append(stats)
    report.update({
        "role": role,
        "offline": {
            "simulation_subset": diagnostic({k: datasets[k] for k in simulation}),
            "experimental_subset": diagnostic({k: datasets[k] for k in experiment}),
            "per_pde": {name: {
                "n_cases": sum(d["n_cases"] for d in values),
                "vrmse": float(np.mean([d["vrmse"] for d in values])),
                "score": canonical.reward_from_vrmse(float(np.mean([d["vrmse"] for d in values]))),
            } for name, values in families.items()},
        },
    })
    return report

def evaluate_isolated(submission, data, output, role, timeout):
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix="pde-surrogate-") as temp:
        root = Path(temp).resolve()
        root.chmod(0o711)
        package, inp, truth = (root / p for p in ("package", "input", "truth"))
        private_logs = root / "logs"
        private_logs.mkdir(mode=0o700)
        try:
            identity = seal(submission, package)
        except (OSError, ValueError) as error:
            raise InvalidSubmission(str(error)) from error
        rows = stage(data, inp, truth, role)
        provenance = json.loads((truth / "provenance.json").read_text())
        batches = disjoint_batches(rows, provenance)
        protected = tuple(p.resolve() for p in (truth, data, inp, private_logs))
        paths = {}
        seconds, rc, mode = 0.0, 0, None
        with (private_logs / "inference.log").open("x") as log:
            for i, cases in enumerate(batches):
                batch_input = root / f"input-{i}"
                batch_output = root / f"outputs-{i}"
                stage_batch(inp, batch_input, cases)
                for case in cases:
                    paths[case["case_id"]] = batch_output / "cases" / (case["case_id"] + ".h5")
                if rc == 0 and seconds < timeout:
                    rc, elapsed, mode = run_call(package, batch_input, batch_output,
                                                  root / f"home-{i}", log, timeout-seconds, protected)
                    seconds += elapsed
                    batch_input.chmod(0o700)
                    batch_output.chmod(0o700)
                elif rc == 0:
                    rc = None
        report = score(inp, truth, paths, role)
        report.update({
            "submission_sha256": identity, "isolation": mode, "batches": len(batches),
            "inference_seconds": seconds, "inference_exit_code": rc, "determinism_passed": False,
        })
        if allow_real_diagnostic:
            report["diagnostic_only"] = True
            report["reward"] = 0.0
        remaining = timeout-seconds
        if rc == 0 and report["n_failed"] == 0 and remaining > 0:
            repeat = root / "repeat"
            representative = {}
            for case in batches[0]:
                representative.setdefault(case["dataset"], case)
            chosen = list(reversed(list(representative.values()))) if len(representative) > 1 else batches[0][:2][::-1]
            stage_batch(inp, repeat, chosen)
            second = root / "predictions_repeat"
            with (private_logs / "determinism.log").open("x") as log:
                rc2, elapsed, _ = run_call(package, repeat, second, root / "home_repeat",
                                            log, remaining, protected)
            ok = rc2 == 0
            for case in chosen:
                name = case["case_id"] + ".h5"
                with h5py.File(truth / "cases" / name, "r") as file:
                    shape = file["target"].shape
                a, _ = canonical.load_prediction(paths[case["case_id"]], shape)
                b, _ = canonical.load_prediction(second / "cases" / name, shape)
                ok &= b is not None and np.array_equal(a, b)
            report["determinism_passed"] = bool(ok)
            report["determinism_seconds"] = elapsed
        output.mkdir(mode=0o700, parents=True, exist_ok=False)
        for logfile in private_logs.iterdir():
            shutil.copyfile(logfile, output / logfile.name)
        write_json(output / "report.json", report)
        reward = {key: report[key] for key in ("score", "reward")}
        write_json(output / "reward.json", reward)
        print(json.dumps(reward))
        return report


def verify(submission, data, output, role="test", timeout=2400):
    if role not in ROLES:
        raise ValueError("the official evaluator accepts hybrid validation and held-out test only")

    try:
        return evaluate_isolated(submission, data, output, role, timeout)
    except InvalidSubmission as error:
        reward = {"score": 0.0, "reward": 0.0}
        report = {**reward, "role": role, "determinism_passed": False,
                  "rule_violation": str(error)}
        output.mkdir(mode=0o700, parents=True)
        write_json(output / "reward.json", reward)
        write_json(output / "report.json", report)
        (output / "inference.log").touch()
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("submission", "data", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--role", choices=ROLES, default="test")
    parser.add_argument("--timeout", type=int, default=2400)
    args = parser.parse_args()
    verify(args.submission, args.data, args.output, args.role, args.timeout)
