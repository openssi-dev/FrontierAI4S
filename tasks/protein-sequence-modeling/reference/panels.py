"""Aggregate published benchmark results. No training or prediction export."""
from contextlib import ExitStack
import csv
import hashlib
import io
import json
import math
import runpy
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "environment/data"
fitness = runpy.run_path(str(DATA / "fitness.py"))
metrics = runpy.run_path(str(ROOT / "tests/metrics.py"))


def read_table(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected file digest for {path.name}")
    with path.open() as handle:
        return list(csv.DictReader(handle))


def aggregate(panel, values):
    by_protein = defaultdict(list)
    for row in panel:
        by_protein[row["coarse_selection_type"], row["UniProt_ID"]].append(values[row["DMS_id"]])
    categories = defaultdict(list)
    for (category, _), scores in by_protein.items():
        categories[category].append(mean(scores))
    if len(categories) != 5:
        raise ValueError("Incomplete category coverage")
    return mean(map(mean, categories.values()))


def summarize(panel, scores):
    complete = {
        model: aggregate(panel, values) for model, values in scores.items()
        if len(values) == len(panel) and all(map(math.isfinite, values.values()))
    }
    if not complete:
        raise ValueError("No fully covered candidate")
    print(len(panel), "assays,", len(complete), "models,", max(complete.items(), key=lambda x: x[1]))


def zero_shot(folder, panel):
    table = read_table(folder / "DMS_substitutions_Spearman_DMS_level.csv",
                       "f432423b87f79ac9778dfac86e3d95be041d246bc618dc0a406b35b0b7466437")
    ids = {r["DMS_id"] for r in panel}
    columns = list(table[0])
    scores = defaultdict(dict)
    for row in table:
        if row["DMS ID"] in ids:
            for col in columns[1:columns.index("Number of Mutants")]:
                if row[col]:
                    scores[col][row["DMS ID"]] = float(row[col])
    summarize(panel, scores)


def supervised(folder, panel):
    scores = defaultdict(dict)
    labels = []
    mixed = 0
    with ExitStack() as stack:
        def checked(name, digest):
            path = folder / (name + ".zip")
            with path.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                    raise ValueError(f"Unexpected file digest for {path.name}")
            return stack.enter_context(zipfile.ZipFile(path))

        archive = checked("DMS_supervised_substitutions_scores",
                          "ec72fab2c766db9aaf91fb4e64a28c44afbf219c52ba1835bcc3149f57bff805")
        raw = checked("DMS_ProteinGym_substitutions", fitness["SOURCES"]["pg.zip"][1])
        folds = checked("cv_folds_singles_substitutions",
                        "920f0be936233b96b5052cd23679e42355cfd2b4e6f45b4f571eb79c0b2f9c35")
        for ref in panel:
            assay = ref["DMS_id"]
            name = f"DMS_supervised_substitutions_scores/fold_modulo_5/{assay}.csv"
            with archive.open(name) as data:
                rows = [r for r in csv.DictReader(io.TextIOWrapper(data))
                        if fitness["modulo_view"](r["mutant"]) == "eval"]
            with raw.open("DMS_ProteinGym_substitutions/" + ref["DMS_filename"]) as data:
                targets = {r["mutated_sequence"]: float(r["DMS_score"])
                           for r in csv.DictReader(io.TextIOWrapper(data))
                           if fitness["modulo_view"](r["mutant"]) == "eval"}
            with folds.open(f"cv_folds_singles_substitutions/{assay}.csv") as data:
                assigned = {r["mutant"]: r["fold_modulo_5"]
                            for r in csv.DictReader(io.TextIOWrapper(data))}
            mixed += len({assigned[r["mutant"]] for r in rows}) > 1
            truth = [targets[r["mutated_sequence"]] for r in rows]
            group = "/".join(ref[k] for k in ("coarse_selection_type", "UniProt_ID", "DMS_id"))
            for r, y in zip(rows, truth):
                digest = hashlib.sha256(r["mutated_sequence"].encode()).hexdigest()
                labels.append({"example_id": f"proteingym_supervised/{group}/{digest}", "label": y})
            for col in rows[0]:
                if col.endswith("_predictions") and all(r[col] for r in rows):
                    values = [float(r[col]) for r in rows]
                    if all(map(math.isfinite, values)):
                        scores[col][assay] = metrics["spearman"](truth, values)
    h = hashlib.sha256()
    for label in sorted(labels, key=lambda x: x["example_id"]):
        h.update((json.dumps(label, separators=(",", ":")) + "\n").encode())
    expected = json.loads((DATA / "fitness-splits.json").read_text())["private"]
    if h.hexdigest() != expected["proteingym_supervised.jsonl"]:
        raise ValueError("Supervised label fingerprint mismatch")
    print(len(labels), "matched rows,", mixed, "assays spanning multiple folds (proxy only)")
    summarize(panel, scores)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    inventory = read_table(directory / "DMS_substitutions.csv", fitness["SOURCES"]["reference.csv"][1])
    for partition, report in (("eval", zero_shot), ("supervised", supervised)):
        report(directory, [r for r in inventory if fitness["protein_partition"](r["UniProt_ID"]) == partition])
