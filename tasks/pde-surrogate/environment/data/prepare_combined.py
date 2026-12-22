"""Stage pinned measured cohorts and simulation validation for the PDE runner."""
import argparse
import subprocess
import sys
from pathlib import Path

from simulation import prepare_validation
from experimental import ROLES, audit_pair, open_record
from files import hash_file, read_json

DATA = Path(__file__).resolve().parent


def prepare(root):
    private = root / "verifier-upstream"
    measured = private / "experimental"
    simulation = private / "simulation-validation"
    lock = read_json(DATA / "experiments.lock.json")
    if not measured.exists():
        subprocess.run([sys.executable, str(DATA / "experimental" / "prepare_experiments.py"), str(measured),
                        "--sources", str(root / "measurement-cache")], check=True)
    audit_pair(measured / "validation", measured / "test", lock["experimental"])
    for role in ROLES:
        manifest = measured / role / "manifest.json"
        if hash_file(manifest) != lock["roles"][role]["experiment_sha256"]:
            raise ValueError(f"Incorrect {role} experimental manifest")
        for record in read_json(manifest)["records"]:
            with open_record(measured / role, record):
                pass
    if not simulation.exists():
        prepare_validation.prepare(root / "agent", simulation)
    if hash_file(simulation / "input/index.json") != lock["simulation_validation_index_sha256"]:
        raise ValueError("Incorrect simulation validation index")
    for case in read_json(simulation / "input/index.json")["cases"]:
        for view in ("input", "truth"):
            path = simulation / view / "cases" / (case["case_id"] + ".h5")
            if not path.is_file():
                raise FileNotFoundError(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    prepare(parser.parse_args().root)
