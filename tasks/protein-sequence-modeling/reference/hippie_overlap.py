"""Count unordered full-sequence pair overlap without reading verifier labels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def audit(verifier, folder, prefix):
    digest = json.loads((ROOT / "environment/data/hippie-splits.json").read_text())
    with verifier.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != digest["public/verifier"]["human_ppi.jsonl"]:
            raise ValueError("Wrong HIPPIE verifier input")
    with verifier.open() as handle:
        target = {tuple(sorted(json.loads(line)["features"].values())) for line in handle}
    sequences = {}
    with (folder / "proteins.fasta").open() as handle:
        for line in handle:
            if line.startswith(">"):
                key = line[1:].split()[0]
                sequences[key] = ""
            else:
                sequences[key] += line.strip()
    seen = set()
    train = "train_clean" if prefix else "train"
    for part in (train, "validation_selection", "validation_calibration"):
        with (folder / f"{prefix}{part}.csv").open() as handle:
            found = {tuple(sorted((sequences[r["query"]], sequences[r["text"]])))
                     for r in csv.DictReader(handle)}
        matches = target & found
        print(part, len(matches))
        seen.update(matches)
    print("union", len(seen))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("verifier", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--bernett", action="store_true")
    args = parser.parse_args()
    audit(args.verifier, args.folder, "" if args.bernett else "human_")
