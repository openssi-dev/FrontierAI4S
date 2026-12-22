"""Context-only reference predictors for the original forecast ABI."""
import argparse
import json
from pathlib import Path
import shutil

import h5py
import numpy as np

CONTRACT = "pde-surrogate-rollout/v1"


def infer(input_dir, output_dir, kind):
    index = json.loads((input_dir / "index.json").read_text())
    if index["contract"] != CONTRACT:
        raise ValueError("unsupported input contract")
    (output_dir/"cases").mkdir(parents=True, exist_ok=True)
    for case in index["cases"]:
        name = case["case_id"]+".h5"
        with h5py.File(input_dir/"cases"/name, "r") as f:
            last = f["input"][-1]
            valid = (np.broadcast_to(f["input_valid"][-1], last.shape)
                     if "input_valid" in f else np.ones(last.shape, dtype=bool))
        if kind == "mean":
            count = valid.sum(axis=(-1, -2))
            mean = np.divide(np.where(valid, last, 0).sum(axis=(-1, -2)), count,
                             out=np.zeros(len(last), dtype=np.float32), where=count > 0)
            last = np.broadcast_to(mean[:, None, None], last.shape)
        prediction = np.broadcast_to(last, (case["n_steps_out"], *last.shape))
        with h5py.File(output_dir/"cases"/name, "x") as f:
            f["prediction"] = prediction.astype(np.float32)


def package(kind, output):
    output.mkdir(parents=True)
    shutil.copyfile(__file__, output/"control.py")
    (output/"method.json").write_text(json.dumps({"kind": kind})+"\n")
    (output/"infer.sh").write_text('#!/usr/bin/env bash\nset -euo pipefail\n'
                                  'exec python3 "$(dirname "$0")/control.py" infer "$1" "$2"\n')
    (output/"infer.sh").chmod(0o755)
    (output/"model_manifest.json").write_text(json.dumps({
        "contract": CONTRACT, "context_frames": 4, "name": kind, "method": "control",
        "parameter_updates": "none", "pretrained_assets": [], "sources_used": [],
    }, indent=2)+"\n")
    (output/"README.md").write_text(f"# {kind.capitalize()}\n\n"
                                    "The forecast is computed from the last observed context frame.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("infer")
    run.add_argument("inputs", type=Path)
    run.add_argument("outputs", type=Path)
    build = sub.add_parser("package")
    build.add_argument("kind", choices=("persistence", "mean"))
    build.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "package":
        package(args.kind, args.output)
    else:
        mode = json.loads(Path(__file__).with_name("method.json").read_text())["kind"]
        infer(args.inputs, args.outputs, mode)
