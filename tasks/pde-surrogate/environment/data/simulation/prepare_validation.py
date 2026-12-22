"""Stage the 585 canonical simulation validation windows for an isolated broker."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

DATA = Path(__file__).resolve().parents[1]
EVALUATION = DATA.parent / "evaluation"
sys.path.insert(0, str(EVALUATION))
from files import hash_file, read_json


def prepare(cache, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp)
        cases, staged = work / "cases.json", work / "validation"
        staged.mkdir(mode=0o700)
        subprocess.run([sys.executable, str(EVALUATION / "make_valid_cases.py"),
                        "--manifest", str(DATA / "split.json"), "--out", str(cases)], check=True)
        subprocess.run([sys.executable, str(EVALUATION / "make_cases.py"), "--data", str(cache),
                        "--manifest", str(cases), "--split", "valid", "--input", str(staged / "input"),
                        "--truth", str(staged / "truth"), "--context-frames", "4"], check=True)
        if hash_file(staged / "input" / "index.json") != read_json(
                DATA / "experiments.lock.json")["simulation_validation_index_sha256"]:
            raise ValueError("validation index differs from the canonical split")
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.data, args.output)
