"""Prepare and audit a training-only view of the exact FrontierAI4S corpus."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np

LOCK = Path(__file__).with_name("training.lock.json")
MANIFEST = "training-split.json"
RECEIPT = "training-receipt.json"
POOL_KEYS = ("source", "dataset", "file", "trajectories")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(path.read_text())


def source_path(row):
    path = Path(row["source"]) / row["file"]
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("unsafe corpus path")
    return path


def training_manifest(lock):
    return {
        "schema": "pde-surrogate-split/v1", "contract": "pde-surrogate-rollout/v1",
        "corpus": "full-original-training-only", "context_frames": lock["context_frames"],
        "n_steps_out": lock["n_steps_out"], "n_steps_out_long": lock["n_steps_out_long"],
        "pools": {"train": [{k: row[k] for k in POOL_KEYS} for row in lock["files"]], "valid": []},
        "cases": [],
    }


def ape_ids(start, end):
    return {f"sim{i}" for i in range(start, end)}


def check_shapes(path, row, selected=True):
    start, end = row["trajectories"]
    steps, channels, x, y = row["trajectory_shape"]
    with h5py.File(path, "r") as h:
        if row["source"] == "ape2d-full":
            required = ape_ids(start, end) if selected else ape_ids(0, row["upstream_trajectories"])
            if set(h["sims"]) != required or (selected and set(h) != {"sims"}):
                raise ValueError(f"unexpected trajectory membership: {path}")
            if not {"PDE", "Fields", "Fields Scheme", "Dt"} <= set(h["sims"].attrs):
                raise ValueError(f"incomplete physical metadata: {path}")
            if any(h["sims"][key].shape != (steps, channels, x, y) for key in required):
                raise ValueError(f"unexpected trajectory shape: {path}")
        elif row["source"] == "pdearena-ns":
            group = h[next(iter(h.keys()))]
            if start or any(group[k].shape != (end, steps, x, y) for k in ("u", "vx", "vy")):
                raise ValueError(f"unexpected PDEArena training membership: {path}")
        else:
            if start or int(h.attrs["n_trajectories"]) != end:
                raise ValueError(f"unexpected Well training membership: {path}")
            fields = [d for key in ("t0_fields", "t1_fields", "t2_fields") for d in h[key].values()]
            if not fields or any(d.shape[:4] != (end, steps, x, y) for d in fields):
                raise ValueError(f"unexpected Well training shape: {path}")


def extract_ape(source, dest, row):
    start, end = row["trajectories"]
    with h5py.File(source, "r") as old, h5py.File(dest, "x") as new:
        target = new.create_group("sims", track_order=True)
        target.attrs.update(old["sims"].attrs)
        for i in range(start, end):
            name = f"sim{i}"
            old.copy(old["sims"][name], target, name)
    # Hash logical array bytes in canonical order to confirm that copying and
    # dropping whole-file normalization left the original trajectory values intact.
    fingerprints = []
    for path in (source, dest):
        hash_ = hashlib.sha256()
        with h5py.File(path, "r") as h:
            for i in range(start, end):
                array = h["sims"][f"sim{i}"][()]
                hash_.update(memoryview(np.ascontiguousarray(array)).cast("B"))
        fingerprints.append(hash_.hexdigest())
    if fingerprints[0] != fingerprints[1]:
        raise ValueError(f"train array bytes changed while cutting {source}")
    return fingerprints[0]


def prepare(cache, output, lock_path=LOCK, workers=3):
    lock = read_json(lock_path)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".original-train-", dir=output.parent) as tmp:
        staged = Path(tmp) / "corpus"
        staged.mkdir()

        def stage(row):
            rel = source_path(row)
            source, dest = cache / rel, staged / rel
            if source.stat().st_size != row["bytes"] or digest(source) != row["sha256"]:
                raise ValueError(f"upstream hashes disagree: {rel}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            original_array_sha = None
            if row["source"] == "ape2d-full":
                check_shapes(source, row, selected=False)
                original_array_sha = extract_ape(source, dest, row)
                staged_hash = digest(dest)
            else:
                if row["trajectories"] != [0, row["upstream_trajectories"]]:
                    raise ValueError(f"cannot mount a mixed-trajectory upstream file: {rel}")
                dest.hardlink_to(source)
                staged_hash = row["sha256"]
            check_shapes(dest, row)
            print(f"prepared {rel}", flush=True)
            return {
                "file": rel.as_posix(), "mounted_sha256": staged_hash,
                "upstream_sha256": row["sha256"], "selected_array_sha256": original_array_sha,
                "trajectories": row["trajectories"],
            }

        with ThreadPoolExecutor(max_workers=workers) as pool:
            receipts = list(pool.map(stage, lock["files"]))
        write_json(staged / MANIFEST, training_manifest(lock))
        write_json(staged / RECEIPT, {"corpus_lock_sha256": digest(lock_path), "files": receipts})
        staged.rename(output)


def verify(root, lock_path=LOCK, workers=3):
    lock = read_json(lock_path)
    receipt = read_json(root / RECEIPT)
    if receipt["corpus_lock_sha256"] != digest(lock_path) or read_json(root / MANIFEST) != training_manifest(lock):
        raise ValueError("training mount does not match the canonical lock")
    allowed = {source_path(row).as_posix() for row in lock["files"]}
    discovered = set()
    for path in root.rglob("*"):
        if path.is_symlink() or (not path.is_file() and not path.is_dir()):
            raise ValueError(f"nonregular mount entry: {path}")
        if path.is_file():
            discovered.add(path.relative_to(root).as_posix())
    if allowed | {RECEIPT, MANIFEST} != discovered:
        raise ValueError(f"unexpected or missing data in training mount: {sorted(discovered ^ (allowed | {RECEIPT, MANIFEST}))}")
    rec = {r["file"]: r for r in receipt["files"]}
    if set(rec) != allowed or len(rec) != len(receipt["files"]):
        raise ValueError("training receipt does not cover the exact canonical paths")

    def validate(row):
        rel = source_path(row).as_posix()
        evidence = rec[rel]
        p = root / rel
        if (evidence["upstream_sha256"] != row["sha256"] or evidence["trajectories"] != row["trajectories"]
                or digest(p) != evidence["mounted_sha256"]):
            raise ValueError(f"training receipt does not match mounted bytes: {rel}")
        if row["source"] != "ape2d-full" and evidence["mounted_sha256"] != row["sha256"]:
            raise ValueError(f"full training source changed: {rel}")
        check_shapes(p, row)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(validate, lock["files"]))
    counts = Counter()
    for row in lock["files"]:
        lo, hi = row["trajectories"]
        counts[row["dataset"]] += hi - lo
    return dict(sorted(counts.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--upstream-cache", type=Path)
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.upstream_cache is not None:
        prepare(args.upstream_cache, args.root, args.lock, args.workers)
    print(json.dumps(verify(args.root, args.lock, args.workers), indent=2))


if __name__ == "__main__":
    main()
