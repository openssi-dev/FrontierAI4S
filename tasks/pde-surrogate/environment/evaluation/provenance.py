"""Submission provenance checks for the simulation training contract."""
from pathlib import Path

from files import hash_file, read_json

CONTRACT = "pde-surrogate-rollout/v1"
TRAINING_LOCK = Path(__file__).resolve().parents[1] / "data" / "training.lock.json"
if not TRAINING_LOCK.is_file():
    TRAINING_LOCK = Path("/tests/training.lock.json")


def validate_manifest(model, lock=TRAINING_LOCK):
    if (not isinstance(model, dict) or model.get("contract") != CONTRACT
            or model.get("context_frames") != 4 or model.get("pretrained_assets") != []
            or model.get("parameter_updates") != "none"):
        raise ValueError("expected a fixed four-frame rollout with no pretrained assets")
    method, sources = model.get("method"), model.get("sources_used")
    if method not in ("control", "solver", "learned", "hybrid") or not isinstance(sources, list):
        raise ValueError("method and training sources must be declared")
    if method in ("control", "solver"):
        if sources:
            raise ValueError("fixed controls and solvers have no training sources")
        return
    if ("original_train" not in sources or any(not isinstance(src, str) or
            (src != "original_train" and not (src.startswith("synthetic:") and src[10:].strip()))
            for src in sources)):
        raise ValueError("learned packages must identify the canonical simulation training pool")
    if model.get("training_lock_sha256") != hash_file(lock):
        raise ValueError("incorrect simulation training fingerprint")


def validate_submission(package, lock=TRAINING_LOCK):
    for name in ("infer.sh", "README.md", "model_manifest.json"):
        if not (package / name).is_file():
            raise ValueError(f"missing submission file {name}")
    validate_manifest(read_json(package / "model_manifest.json"), lock)
