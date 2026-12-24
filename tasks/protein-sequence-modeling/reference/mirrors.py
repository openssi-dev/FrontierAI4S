"""Compare the pinned PEER mirrors with independent sources or original PEER LMDBs."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "environment/data"))
import materialize as data

SOL = "https://huggingface.co/datasets/hazemessam/solubility/resolve/78b55bbb602d3c32dec66731342e470f9883baf1/original/"
DEEPLOC = "https://services.healthtech.dtu.dk/services/DeepLoc-1.0/"
PINS = {
    "deeploc_data.fasta": "ea5b052662dd580d56fab3bf7ebb43bbc215feb96308d45b66a96675874c1f2b",
    "train_src": "26960feaee9e9bde9edb0154f04ab06d739217cc262fd9d2bbf4ac54bf0abc1c",
    "train_tgt": "ad9e4e6253f07f7f08b76a85bf8147d63b674cc16fc61a2d7721ed0a11e85426",
    "val_src": "4b869b7ae014fc490930cee5a36284a8e7dbe80eefcb90e280378a052c64eda4",
    "val_tgt": "0b2bb65e082bf9cbeb9b46cd917aa417511075404d77f491ed9afd7112e71227",
    "test_src": "67e6dc6e104eee78c699b7dc592ffd6a14279abd3bbbd779ac96d7a5f4ab0f11",
    "test_tgt": "ec73662e8911d9bc6de2e9c7d5147b66fb897651c2447f325832c2749c0e48d7",
}


def compare(name, actual, expected, ordered=True):
    if (actual != expected if ordered else Counter(actual) != Counter(expected)):
        raise ValueError(f"{name}: row mismatch")
    print(name, len(actual), "ordered" if ordered else "multiset")


def crop(sequence, half):
    return sequence if len(sequence) <= 2 * half else sequence[:half] + sequence[-half:]


def independent(cache, rows):
    for name, digest in PINS.items():
        base = DEEPLOC if name.endswith(".fasta") else SOL
        data.fitness.fetch(cache / name, base + name, digest, data.sha256)
    for split, prefix in zip(("train", "valid", "test"), ("train", "val", "test")):
        seq = (cache / (prefix + "_src")).read_text().splitlines()
        labels = (cache / (prefix + "_tgt")).read_text().splitlines()
        if split == "test":
            # Two wrapped source records have a repeated target on the continuation.
            for i in (1057, 1047):
                if len(seq[i]) != 910 or labels[i] != labels[i + 1]:
                    raise ValueError("Unexpected wrap")
                seq[i:i+2] = [seq[i] + seq[i + 1]]
                labels.pop(i + 1)
        expected = [(crop(s, 600), int(y)) for s, y in zip(seq, labels, strict=True)]
        compare("solubility/" + split, rows["solubility", split], expected)

    source = {True: [], False: []}
    for record in (cache / "deeploc_data.fasta").read_text().split(">")[1:]:
        header, *lines = record.splitlines()
        fields = header.split()
        code = fields[1].split("-")[-1]
        if code in ("S", "M"):
            source["test" in fields].append((crop("".join(lines), 500), int(code == "S")))
    task = "binary_localization"
    compare(task + "/test", rows[task, "test"], source[True])
    compare(task + "/development", rows[task, "train"] + rows[task, "valid"], source[False], False)


def audit(cache, original):
    cache.mkdir(parents=True, exist_ok=True)
    rows = {}
    for task in data.PARQUET_SPLITS:
        spec = data.SPEC[task]
        for split, view in spec["splits"].items():
            records = data.parquet_rows(task, spec, split, cache)
            values = [(r["primary"], r[spec["target"]]) for r in records]
            if len(values) != spec["counts"][view]:
                raise ValueError("Unexpected size")
            rows[task, split] = values
        if original:
            archive = cache / Path(spec["url"]).name
            if data.md5(archive) != spec["md5"]:
                raise ValueError("Unexpected PEER archive")
            with tempfile.TemporaryDirectory() as tmp:
                data.safe_extract(archive, Path(tmp))
                for split in spec["splits"]:
                    root = spec["inner"]
                    records = data.read_lmdb(Path(tmp) / root / f"{root}_{split}.lmdb")
                    expected = [(x["sequence"], y) for x, y in
                                (data.convert_item(task, spec, r) for r in records)]
                    compare(task + "/" + split, rows[task, split], expected)
    if not original:
        independent(cache, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--original", action="store_true", help="Require both trusted PEER archives")
    args = parser.parse_args()
    audit(args.cache, args.original)
