"""Acquire and materialize the versioned experimental evaluation cohorts."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

DATA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DATA.parent / "evaluation"))
from experimental import ROLES, SCHEMA as EXPERIMENT_SCHEMA, audit_pair, open_record
from files import hash_file, read_json, write_json
import cheng_frap
import fisher_mdck
from fetch_cheng_frap import selected
import ntnu_solitons
import schatz_kolmogorov


EXPERIMENT_ARCHIVES = (
    "https://huggingface.co/datasets/openssi-dev/frontierai4s-pde-surrogate"
    "/resolve/afd79f396a7f8b864e16a29e93c67f39f83160c4"
)
FRAP_ARCHIVE_SHA256 = "3dc5b0ce1cac586c458f4168b7811b1b9ac32685c4affef1fcb8141905fa6916"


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


def extract_frap_samples(archive_path, samples, expected):
    samples.mkdir(mode=0o700, parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive, tempfile.TemporaryDirectory(dir=samples) as tmp:
        staging = Path(tmp)
        members = {}
        for info in archive.infolist():
            label = selected({"name": info.filename})
            if label is None:
                continue
            name = f"{label}.tif"
            if name not in expected or name in members:
                raise ValueError(f"unexpected FRAP archive member for {name}")
            members[name] = info
        if members.keys() != expected.keys():
            raise ValueError("FRAP archive is missing required samples")
        for name, info in members.items():
            target = staging / name
            with archive.open(info) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=2**20)
            if digest(target) != expected[name]:
                raise ValueError(f"incorrect FRAP source checksum for {name}")
        for name in members:
            (staging / name).replace(samples / name)


def acquire_measurements(root, profiles, workers):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    mdck = profiles["fisher-mdck"]
    kdv = profiles["kdv-ntnu-solitary-wave"]
    frap = profiles["diffusion-frap"]
    requests = [
        (root / "fisher-csv.zip", f"{EXPERIMENT_ARCHIVES}/csv_data.zip", mdck["archive_sha256"]),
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
        archive = root / "frap" / "Figure_1.zip"
        archive.parent.mkdir(mode=0o700, exist_ok=True)
        download(archive, f"{EXPERIMENT_ARCHIVES}/Figure_1.zip", FRAP_ARCHIVE_SHA256)
        extract_frap_samples(archive, samples, frames)
    for name, sha in frames.items():
        if digest(samples / name) != sha:
            raise ValueError(f"incorrect FRAP source checksum for {name}")


def prepare_experiments(raw, staging, lock):
    registered = lock["experimental"]
    mdck_source = raw / "fisher-csv.zip"
    kdv_source = raw / "ntnu-processed.zip"
    for source, scenario in ((mdck_source, fisher_mdck.SCENARIO), (kdv_source, ntnu_solitons.SCENARIO)):
        if hash_file(source) != registered[scenario]["archive_sha256"]:
            raise ValueError(f"incorrect source checksum for {source.name}")
    with ZipFile(mdck_source) as mdck, ZipFile(kdv_source) as kdv:
        for role in ROLES:
            destination = staging / role
            destination.mkdir(mode=0o700)
            records = fisher_mdck.prepare_records(mdck, destination, registered[fisher_mdck.SCENARIO], role)
            records.append(cheng_frap.prepare_record(raw / "frap" / "cheng-frap-samples", destination,
                                                     registered[cheng_frap.SCENARIO], role))
            records.append(schatz_kolmogorov.prepare_record(raw, destination,
                                                          registered[schatz_kolmogorov.SCENARIO], role))
            records += ntnu_solitons.prepare_records(kdv, destination, registered[ntnu_solitons.SCENARIO], role)
            locked = lock["roles"][role]
            counts = Counter()
            for record in records:
                with open_record(destination, record):
                    pass
                counts[record["original_dataset"]] += len(record["windows"])
            manifest = destination / "manifest.json"
            write_json(manifest, {"schema": EXPERIMENT_SCHEMA, "role": role, "records": records})
            if dict(counts) != locked["experimental_counts"] or hash_file(manifest) != locked["experiment_sha256"]:
                raise ValueError(f"observations differ from the pinned {role} cohort")
    audit_pair(staging / "validation", staging / "test", registered)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sources", type=Path, required=True)
    args = parser.parse_args()
    lock = read_json(DATA / "experiments.lock.json")
    acquire_measurements(args.sources, lock["experimental"], 4)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staging = Path(tmp) / "experiment"
        staging.mkdir(mode=0o700)
        prepare_experiments(args.sources, staging, lock)
        staging.rename(args.output)


if __name__ == "__main__":
    main()
