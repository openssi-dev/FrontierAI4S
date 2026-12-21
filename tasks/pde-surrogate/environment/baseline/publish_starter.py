"""Publish the original starter with checked simulation training provenance."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ENVIRONMENT = Path(__file__).resolve().parents[1]
DATA = ENVIRONMENT / "data"
sys.path.insert(0, str(DATA if (DATA / "prepare_training.py").is_file() else ENVIRONMENT / "corpus"))
from prepare_training import LOCK, digest, read_json, training_manifest, write_json


def publish(run, output):
    configuration = read_json(run/"config.json")
    if configuration.get("missing_pools") or configuration.get("context") != 4:
        raise ValueError("the official starter requires the complete original training pool")
    manifest = Path(configuration["manifest"])
    training = training_manifest(read_json(LOCK))
    datasets = {r["dataset"] for r in training["pools"]["train"]}
    if read_json(manifest) != training or set(read_json(run/"normalization.json")) != datasets:
        raise ValueError("starter normalization or training manifest lacks original datasets")
    subprocess.run([sys.executable, str(Path(__file__).with_name("starter")/"publish.py"),
                    str(run), str(output)], check=True)
    model_path = output/"model_manifest.json"
    model = read_json(model_path)
    model.update({"method": "learned", "parameter_updates": "none", "sources_used": ["original_train"],
                  "training_lock_sha256": digest(LOCK)})
    write_json(model_path, model)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    publish(a.run, a.output)
