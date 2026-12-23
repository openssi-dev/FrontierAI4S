"""Sensitivity analysis only. Never emit a frontier for incomplete evidence."""
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
metrics = runpy.run_path(str(HERE.parent / "tests/metrics.py"))
LEGACY = json.loads((HERE / "legacy.json").read_text())["tasks"]
RETAINED = ("solubility", "subcellular_localization", "binary_localization",
            "fold", "secondary_structure", "yeast_ppi", "ppi_affinity")


def scenario(human_ba, supervised=0.6288834544969631):
    if not 0 <= human_ba <= 1 or not -1 <= supervised <= 1:
        raise ValueError("Invalid scenario inputs")
    inputs = {k: {LEGACY[k]["metric"]: LEGACY[k]["value"]} for k in RETAINED}
    inputs.update(
        proteingym_zero_shot={"spearman": 0.49427589743589745},
        proteingym_supervised={"spearman": supervised},
        flip2={"spearman": (0.509 + 0.516) / 2},
        human_ppi={"balanced_accuracy": human_ba},
    )
    if set(inputs) != set(metrics["TASKS"]):
        raise ValueError("Suite changed")
    details = {k: {"skill": metrics["task_skill"](k, v)} for k, v in inputs.items()}
    # No paired predictions to certify. Keep the grader's invalid status and
    # use only its arithmetic breakdown for the conditional calculation.
    result = metrics["aggregate_pillars"](details)
    if result["score"] is not None:
        raise ValueError("Expected unverified PPI rows to block official scoring")
    return result["pillars"]


if __name__ == "__main__":
    print("Illustrative only. No verified frontier.")
    for ba in (0.5, 0.6, 0.7, 0.8):
        pillars = scenario(ba)
        print("Assumed HIPPIE BA", ba, "conditional mean", sum(pillars.values()) / 4, pillars)
