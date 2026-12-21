#!/usr/bin/env python3
"""Stream the single benchmark model into the sharded prediction contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from numcodecs import Blosc
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
import zarr

from prediction_contract import DENSE_TRACKS, MAX_JUNCTION_PAIRS, MAX_USAGE_SITES, PREDICTION_SCHEMA
from dataset import AlphaGenomeDataset
from model import CENTER, load_model


COMPRESSOR = Blosc(cname="zstd", clevel=7, shuffle=Blosc.BITSHUFFLE)


def select_junction_positions(site_logits: Tensor, limit: int = 512) -> Tensor:
    """Select the top sites per class and return them in genomic order."""
    count = min(limit, site_logits.shape[1])
    selected = []
    for site_type in range(4):
        coordinates = torch.topk(site_logits[..., site_type], count, dim=1).indices
        coordinates = coordinates.sort(dim=1).values
        if count < limit:
            coordinates = F.pad(coordinates, (0, limit - count), value=-1)
        selected.append(coordinates)
    return torch.stack(selected, dim=1)


def write_full(model, dna, group, halves):
    def write(name, tensor):
        array = tensor.float().cpu().numpy().astype(np.float16)
        group.create_dataset(name, data=array, chunks=array.shape, compressor=COMPRESSOR)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        base, bins, pair = model.embeddings(dna)
        for family in DENSE_TRACKS:
            write(family, model.dense(bins, family)[0])
        write("contact_maps", model.contact(pair)[0])
        logits = model.logits(base)
        write("splice_sites", logits[0, CENTER])
        usage_positions = logits[0, CENTER].amax(-1).topk(MAX_USAGE_SITES).indices.sort().values
        group.create_dataset("splice_usage_positions", data=usage_positions.int().cpu().numpy())
        write("splice_usage", model.usage(base, usage_positions)[0])
        positions = select_junction_positions(logits)
        cube = model.junctions(base, positions)[0]
        candidates = []
        for half in (0, 1):
            scores = cube[..., halves == half].amax(-1)
            best = scores.flatten().topk(MAX_JUNCTION_PAIRS // 2)
            row, col = best.indices // scores.shape[1], best.indices % scores.shape[1]
            candidates.append((torch.full_like(row, half), positions[0, half * 2, row],
                               positions[0, half * 2 + 1, col], cube[row, col]))
        strand, donor, acceptor, values = (torch.cat(parts) for parts in zip(*candidates))
        group.create_dataset("junction_half", data=strand.byte().cpu().numpy().astype(np.int8))
        group.create_dataset("junction_donor", data=donor.int().cpu().numpy())
        group.create_dataset("junction_acceptor", data=acceptor.int().cpu().numpy())
        write("junctions", torch.asinh(values.float()))


def main(input_root: Path, output_root: Path, checkpoint: Path, split: str = "test", *, store=None, selection=slice(None)) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(checkpoint, device)
    dataset = AlphaGenomeDataset(input_root, split, include_targets=False)
    output_root.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(store if store is not None else str(output_root / "predictions.zarr"), mode="w")
    ids = []
    with torch.inference_mode():
        for index in range(len(dataset))[selection]:
            sample = dataset[index]
            example_id = sample["example_id"]
            dna = sample["dna"][None].to(device)
            group = root.create_group(f"examples/{example_id}")
            write_full(model, dna, group, dataset.junction_track_halves.to(device))
            ids.append(example_id)
            print(json.dumps({"event": "predict", "example": len(ids), "total": len(dataset)}), flush=True)
    root.attrs.update({"schema": PREDICTION_SCHEMA, "example_ids": ids})
    (output_root / "example_ids.json").write_text(json.dumps(ids) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_root", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).resolve().parent / "last.pt")
    parser.add_argument("--split", default="test", choices=("valid", "test"),
                        help="manifest to predict; the verifier uses test, local validation uses valid")
    args = parser.parse_args()
    main(args.input_root, args.output_root, args.checkpoint, args.split)
