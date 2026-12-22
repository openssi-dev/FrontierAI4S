"""Pinned Function inputs. Assignment uses identifiers and sequences only."""
import csv
import gzip
import hashlib
import io
import math
import urllib.request
import zipfile

ZERO = "proteingym_zero_shot"
SUPERVISED = "proteingym_supervised"
FLIP = "flip2"
TASKS = (ZERO, SUPERVISED, FLIP)
FLIP_ROOT = "https://flip.protein.properties/assets/splits"
SOURCES = {
    "reference.csv": (
        "https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/"
        "144fe22b07dfaeec2b366f2346203a9838a55b4c/reference_files/DMS_substitutions.csv",
        "a8f498011532a74aa9fe556a50555a75e928c5837d19c06a87592ae04049b308"),
    "pg.zip": (
        "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip",
        "3a83766254ac9ac9984ec25cb73c6e010ea4418f5e35f143933e6b6e6473b921"),
    "trpb.csv.gz": (f"{FLIP_ROOT}/trpb/two_to_many.csv.gz",
                    "8b5efc0af93d8941a8bc43c6483dee685a59c536a2119656c95d1d2548e17633"),
    "hydro.csv.gz": (f"{FLIP_ROOT}/hydro/three_to_many.csv.gz",
                     "10708234ac646b7b7db38c37baecfb1901b71b2d9e26816e892ea2dcc7b3930d"),
}


def protein_partition(protein):
    # Keep near-identical scaffolds together, including shared GFP variants.
    aliases = {"Q8WTC7_9CNID": "GFP_AEQVI", "I6TAH8_I68A0": "NCAP_I34A1"}
    protein = aliases.get(protein, protein)
    bucket = int(hashlib.sha256(protein.encode()).hexdigest(), 16) % 5
    return ("fit", "eval", "tune", "supervised", "supervised")[bucket]


def modulo_view(mutant):
    if ":" in mutant:
        return None
    position = int(mutant[1:-1])
    if position < 1:
        raise ValueError(mutant)
    return ("eval", "tune", "fit", "fit", "fit")[position % 5]


def flip_view(split, validation):
    if split == "test" and validation == "False":
        return "eval"
    if split == "train" and validation in ("False", "True"):
        return "tune" if validation == "True" else "fit"
    raise ValueError(f"Invalid FLIP2 membership: {split}, {validation}")


def add_row(views, task, view, group, sequence, value):
    # Source ordering can reveal fitness. Use a stable sequence key instead.
    digest = hashlib.sha256(sequence.encode()).hexdigest()
    value = float(value)
    if not sequence or not math.isfinite(value):
        raise ValueError(f"Invalid {task} row in {group}")
    views[view][task].append({
        "example_id": f"{task}/{group}/{digest}", "task": task,
        "features": {"sequence": sequence}, "label": value,
    })


def fetch(path, url, digest, sha256):
    if not path.exists():
        partial = path.with_name(path.name + ".partial")
        urllib.request.urlretrieve(url, partial)
        if sha256(partial) != digest:
            raise ValueError(f"Checksum mismatch: {url}")
        partial.replace(path)
    if sha256(path) != digest:
        raise ValueError(f"Checksum mismatch: {path}")


def convert(cache, views, sha256):
    for name, (url, digest) in SOURCES.items():
        fetch(cache / name, url, digest, sha256)
    for tasks in views.values():
        for task in TASKS:
            tasks[task] = []

    targets = {}
    with (cache / "reference.csv").open() as source, zipfile.ZipFile(cache / "pg.zip") as archive:
        for ref in csv.DictReader(source):
            protein = ref["UniProt_ID"]
            partition = protein_partition(protein)
            wildtype = ref["target_seq"]
            if targets.setdefault(wildtype, partition) != partition:
                raise ValueError(f"Shared target across partitions: {protein}")
            group = "/".join(ref[key] for key in ("coarse_selection_type", "UniProt_ID", "DMS_id"))
            name = "DMS_ProteinGym_substitutions/" + ref["DMS_filename"]
            with archive.open(name) as data:
                for row in csv.DictReader(io.TextIOWrapper(data)):
                    task, view = ZERO, partition
                    if partition == "supervised":
                        task = SUPERVISED
                        view = modulo_view(row["mutant"])
                        if view is None:
                            continue
                    add_row(views, task, view, group, row["mutated_sequence"], row["DMS_score"])

    for landscape in ("trpb", "hydro"):
        with gzip.open(cache / f"{landscape}.csv.gz", "rt") as source:
            for row in csv.DictReader(source):
                view = flip_view(row["set"], row["validation"])
                add_row(views, FLIP, view, f"FLIP2/{landscape}/{landscape}", row["sequence"], row["target"])

    seen = {}
    for view, tasks in views.items():
        for task in TASKS:
            rows = tasks[task]
            rows.sort(key=lambda row: row["example_id"])
            previous = None
            for row in rows:
                key = row["example_id"]
                if key == previous:
                    raise ValueError(f"Duplicate variant: {key}")
                previous = key
                sequence = row["features"]["sequence"]
                if seen.setdefault(sequence, view) != view:
                    raise ValueError(f"Fitness variant spans splits: {key}")
                if view != "eval" and targets.get(sequence) == "eval":
                    raise ValueError(f"Held-out target in development: {key}")
            print(view, task, len(rows), flush=True)
