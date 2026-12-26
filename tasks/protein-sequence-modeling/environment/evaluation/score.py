#!/usr/bin/env python3
"""Development self-evaluation on labeled splits (same metrics as the grader).

Use --submission to run both inference passes or --predictions for saved files.
"""
import argparse
import hashlib
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import (  # noqa: E402
    MAX_OUTPUT_BYTES,
    PPI_SYMMETRIC_TASKS,
    TASKS,
    aggregate_pillars,
    score_task,
    validate_output_tree,
)


def read_jsonl(path, max_line=None):
    with path.open() as handle:
        for line in handle:
            if max_line and len(line.encode()) > max_line:
                raise ValueError("oversized prediction row")
            yield json.loads(line)


def load_prediction_map(path):
    if path.is_symlink() or path.stat().st_size > MAX_OUTPUT_BYTES:
        raise ValueError("unsafe prediction file")
    found = {}
    for row in read_jsonl(path, max_line=2 * 1024 ** 2):
        if set(row) != {"example_id", "prediction"} or row["example_id"] in found:
            raise ValueError("malformed or duplicate prediction row")
        found[row["example_id"]] = row["prediction"]
    return found


def stage_inputs(labels, root, original=None):
    """Mirror replay's label-free manifest and one-row non-PPI second pass."""
    root.mkdir()
    manifest = {"schema": "peer-protein-input/v2", "view": "verifier", "files": {}, "counts": {}}
    for task in TASKS:
        path = root / f"{task}.jsonl"
        rows = []
        for row in read_jsonl(labels / path.name):
            features = row["features"]
            if original is not None and task in PPI_SYMMETRIC_TASKS:
                features = {"sequence_a": features["sequence_b"], "sequence_b": features["sequence_a"]}
            rows.append({"example_id": row["example_id"], "task": task, "features": features})
            if original is not None and task not in PPI_SYMMETRIC_TASKS:
                break
        if original is not None and task in PPI_SYMMETRIC_TASKS:
            digest = original["files"][path.name]
            random.Random(f"peer-swapped-ppi-v4:{task}:{digest}").shuffle(rows)
        with path.open("w") as out:
            for row in rows:
                out.write(json.dumps(row, separators=(",", ":")) + "\n")
        manifest["counts"][task] = len(rows)
        manifest["files"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--submission", type=Path, help="Run the package on both input orders.")
    source.add_argument("--predictions", type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--stats", type=Path, default=Path("/workspace/data/stats.json"))
    parser.add_argument(
        "--swapped-predictions",
        type=Path,
        default=None,
        help="Optional directory of swapped (sequence_b, sequence_a) predictions for yeast_ppi/human_ppi.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.submission is None:
        return evaluate(args)
    if args.swapped_predictions:
        parser.error("--swapped-predictions requires --predictions")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        manifest = None
        for name in ("original", "swapped"):
            inputs = root / name
            output = root / (name + "-out")
            output.mkdir()
            manifest = stage_inputs(args.labels, inputs, manifest)
            subprocess.run(["bash", "infer.sh", str(inputs), str(output)], cwd=args.submission,
                           check=True, stdout=sys.stderr)
        for name in ("original", "swapped"):
            try:
                validate_output_tree(root / (name + "-out"))
            except (OSError, ValueError) as error:
                parser.error(f"{name} pass: {error}")
        args.predictions = root / "original-out" / "predictions"
        args.swapped_predictions = root / "swapped-out" / "predictions"
        evaluate(args)


def evaluate(args):
    std = (
        json.loads(args.stats.read_text())["ppi_affinity"]["std"]
        if args.stats and args.stats.is_file()
        else None
    )
    details = {}
    for task in TASKS:
        try:
            truth = {r["example_id"]: r["label"] for r in read_jsonl(args.labels / f"{task}.jsonl")}
            found = load_prediction_map(args.predictions / f"{task}.jsonl")
            found_swapped = None
            if task in PPI_SYMMETRIC_TASKS:
                swapped_candidate = (
                    args.swapped_predictions / f"{task}.jsonl"
                    if args.swapped_predictions is not None
                    else args.predictions / f"{task}_swapped.jsonl"
                )
                if swapped_candidate.is_file():
                    found_swapped = load_prediction_map(swapped_candidate)
            details[task] = score_task(
                task, truth, found, std, found_swapped=found_swapped
            ) | {"invalid_reason": None}
        except (OSError, ValueError, TypeError, KeyError, OverflowError, json.JSONDecodeError) as error:
            details[task] = {"reward": 0.0, "skill": 0.0, "invalid_reason": str(error)}
    report = {"tasks": details, **aggregate_pillars(details)}
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
