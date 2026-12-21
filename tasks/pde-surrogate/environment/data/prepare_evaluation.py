"""Build the checksum-verified simulation and measurement views for evaluation."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

DATA = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA.parent / "evaluation"))
import cheng_frap
from dataset import LOCK, SCHEMA, SPLITS, fingerprint, role_manifest
from experimental import CONTRACT, ROLES, SCHEMA as EXPERIMENT_SCHEMA, audit_pair, open_record
from files import hash_file, read_json, write_json
import fisher_mdck
import ntnu_solitons
import schatz_kolmogorov


def simulation_plans(lock):
    split = read_json(DATA / "split.json")
    if split["contract"] != CONTRACT or split["context_frames"] != lock["context_frames"]:
        raise ValueError("unexpected simulation evaluation contract")
    training = {(row["source"], row["file"]): range(*row["trajectories"])
                for row in read_json(DATA / "training.lock.json")["files"]}
    files = {(row["source"], row["file"]): row for row in lock["files"]}
    plans = {role: [row for row in split["cases"] if row["split"] == partition]
             for role, partition in SPLITS.items()}
    for role, cases in plans.items():
        keys = {(row["source"], row["file"]) for row in cases}
        locked = lock["roles"][role]
        if (fingerprint(cases) != locked["cases_sha256"]
                or fingerprint([files[key] for key in sorted(keys)]) != locked["simulation_sources_sha256"]
                or any(row["trajectory"] in training.get((row["source"], row["file"]), ()) for row in cases)):
            raise ValueError(f"noncanonical or training-overlapping simulation cases for {role}")
    return plans, files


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


def prepare(cache, raw, destinations, workers):
    lock = read_json(LOCK)
    plans, files = simulation_plans(lock)
    for role, output in destinations.items():
        if output.exists():
            role_manifest(output, role)
    pending = {role: path for role, path in destinations.items() if not path.exists()}
    if not pending:
        return

    def check(key):
        entry = files[key]
        path = cache / key[0] / key[1]
        if not path.is_file() or path.stat().st_size != entry["bytes"] or hash_file(path) != entry["sha256"]:
            raise ValueError(f"incorrect canonical source size or checksum for {path}")

    used = {(row["source"], row["file"]) for role in pending for row in plans[role]}
    with ThreadPoolExecutor(workers) as pool:
        tuple(pool.map(check, sorted(used)))

    with tempfile.TemporaryDirectory(dir=next(iter(destinations.values())).parent) as temp:
        staging = Path(temp)
        if pending.keys() & set(ROLES):
            prepare_experiments(raw, staging, lock)
        for role, output in pending.items():
            root = staging / f"view-{role}"
            root.mkdir(mode=0o700)
            sim = root / "simulation"
            subprocess.run([
                sys.executable, str(DATA.parent / "evaluation" / "make_cases.py"),
                "--data", str(cache), "--manifest", str(DATA / "split.json"), "--split", SPLITS[role],
                "--input", str(sim / "input"), "--truth", str(sim / "truth"),
                "--context-frames", str(lock["context_frames"]),
            ], check=True)
            if role in ROLES:
                shutil.move(staging / role, root / "experiment")
            write_json(root / "manifest.json", {
                "schema": SCHEMA, "role": role, "simulation_cases": plans[role],
                "staged_sha256": {
                    kind: {p.name: hash_file(p) for p in sorted((sim / kind / "cases").iterdir())}
                    for kind in ("input", "truth")
                },
            })
            role_manifest(root, role)
            root.rename(output)
            print("Prepared", output, flush=True)
