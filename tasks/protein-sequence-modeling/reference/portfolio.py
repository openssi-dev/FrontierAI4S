"""Replay the provisional specialist estimate without changing normalization."""
import argparse
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
metrics = runpy.run_path(str(HERE.parent / "tests/metrics.py"))
LEGACY = json.loads((HERE / "legacy.json").read_text())["tasks"]
RETAINED = ("solubility", "subcellular_localization", "binary_localization",
            "fold", "secondary_structure", "yeast_ppi", "ppi_affinity")


SUPERVISED = 0.629
CONFUSION = ((8720, 1423), (7630, 2479))


def scenario(human_ba, supervised=SUPERVISED):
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
    # Aggregate diagnostics cannot certify all paired predictions (e.g. yeast).
    # Use only the arithmetic breakdown and preserve the missing official score.
    result = metrics["aggregate_pillars"](details)
    if result["score"] is not None:
        raise ValueError("Expected unverified PPI rows to block official scoring")
    return result["pillars"]


def provisional():
    # Rows are true classes and columns are predictions, both in order 0, 1.
    (tn, fp), (fn, tp) = CONFUSION
    if (tn + fp, fn + tp) != (10143, 10109):
        raise ValueError("Expected the filtered HIPPIE class counts")
    human_ba = (tn / (tn + fp) + tp / (fn + tp)) / 2
    pillars = scenario(human_ba)
    return {
        "status": "provisional",
        "human_ppi_ba": human_ba,
        "proteingym_supervised": SUPERVISED,
        "pillars": pillars,
        "raw_estimate": max(0.0, min(1.0, sum(pillars.values()) / len(pillars))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=float, metavar="RAW", help="Preview provisional calibration only")
    args = parser.parse_args()
    result = provisional()
    if args.preview is not None:
        from replay import normalized

        if not 0 <= args.preview <= 1:
            parser.error("Expected a finite raw score in [0, 1]")
        control = 0.00020101676306635139
        result.update(raw_input=args.preview, control=control,
                      unofficial_preview=normalized(args.preview, control, result["raw_estimate"]))
    print(json.dumps(result, indent=2))
