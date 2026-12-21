"""Trusted configuration and staged-data validation for the 12-family profile."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from experimental import CONTRACT, ROLES
from files import hash_file, read_json

LOCK = Path(__file__).resolve().parents[1] / "data" / "evaluation.lock.json"
SPLITS = {"validation": "valid", "test": "test", "test_long": "test_long"}
SCHEMA = "frontier-hybrid-evaluation/v1"


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def simulation_index(cases):
    return {"contract": CONTRACT, "cases": [
        {key: row[key] for key in ("case_id", "dataset", "n_steps_out")} for row in cases
    ]}


def role_manifest(root, role):
    data = read_json(root / "manifest.json")
    lock = read_json(LOCK)["roles"][role]
    cases = data["simulation_cases"]
    expected_members = {"manifest.json", "simulation"} | ({"experiment"} if role in ROLES else set())
    if (data["schema"] != SCHEMA or data["role"] != role
            or {p.name for p in root.iterdir()} != expected_members
            or any(p.is_symlink() for p in root.iterdir())
            or fingerprint(cases) != lock["cases_sha256"]
            or dict(Counter(row["dataset"] for row in cases)) != lock["dataset_counts"]):
        raise ValueError(f"{role}: altered canonical simulation cohort or unexpected mount members")
    if role in ROLES and hash_file(root / "experiment" / "manifest.json") != lock["experiment_sha256"]:
        raise ValueError(f"{role}: unexpected experimental manifest")
    return data


def validate_simulation(root, manifest):
    """Bind verified staged files to their exact original case identities."""
    sim = root / "simulation"
    index = simulation_index(manifest["simulation_cases"])
    if read_json(sim / "input" / "index.json") != index:
        raise ValueError("staged original index changed")
    names = {row["case_id"] + ".h5" for row in index["cases"]}
    checksums = manifest["staged_sha256"]
    if set(checksums) != {"input", "truth"}:
        raise ValueError("simulation staging receipt is incomplete")
    for kind, hashes in checksums.items():
        cases = sim / kind / "cases"
        if set(hashes) != names or {p.name for p in cases.iterdir()} != names:
            raise ValueError(f"wrong staged case membership for {kind}")
        if any(p.is_symlink() or not p.is_file() or hash_file(p) != hashes[p.name] for p in cases.iterdir()):
            raise ValueError(f"wrong staged case checksum for {kind}")
    return sim, index["cases"]
