"""Organizer-only ESMFold2-Fast replay. No native structures are required."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from esm.models.esmfold2 import ESMFold2InputBuilder
from esmfold2_50m.adapter import prepare_request
from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model


@torch.inference_mode()
def predict(request, builder, model, has_esmc):
    if request["run"] != {"seeds": [101], "num_samples": 1}:
        raise ValueError("Expected the frozen v2 sampling policy")
    random.seed(101)
    np.random.seed(101)
    torch.manual_seed(101)
    features, chains = prepare_request(request, builder, seed=101, device=torch.device("cuda"))
    for key in ("msa", "msa_attention_mask", "has_deletion", "deletion_value"):
        features.pop(key, None)
    if not has_esmc:
        if ((features["mol_type"] == 0) & features["token_attention_mask"]).any():
            raise ValueError("Protein tokens require the full ESMC checkpoint")
        batch, length = features["mol_type"].shape
        features["lm_hidden_states"] = torch.zeros(
            (batch, length, model.config.lm_num_layers + 1, model.config.lm_d_model),
            dtype=torch.bfloat16, device="cuda")
    result = model(**features, num_loops=3, num_sampling_steps=50, num_diffusion_samples=1,
                   msa_column_mask_rate=0., msa_subsample_at_inference=False)
    decoded = builder.decode(result, features, chains, num_diffusion_samples=1,
                             complex_id=request["request_id"])
    return (decoded[0] if isinstance(decoded, list) else decoded).complex.to_mmcif()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("suite", "checkpoint", "ccd_cache", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--esmc", type=Path, help="Required for requests containing proteins")
    parser.add_argument("--ids", type=Path, help="Optional newline-delimited subset")
    args = parser.parse_args()
    items = json.loads((args.suite / "suite_manifest.json").read_text())["requests"]
    if args.ids:
        ids = set(args.ids.read_text().splitlines())
        items = [row for row in items if row["request_id"] in ids]
        if len(items) != len(ids):
            raise ValueError("Unexpected request IDs")
    args.output.mkdir(exist_ok=True, parents=True)
    builder = ESMFold2InputBuilder(ccd_cache=args.ccd_cache.resolve())
    model = ESMFold2Model.from_pretrained(str(args.checkpoint.resolve()), load_esmc=False).eval().cuda()
    if args.esmc:
        model.load_esmc(str(args.esmc.resolve()), precision="bf16")
    model.set_kernel_backend(None)
    model.set_chunk_size(64)
    for row in items:
        rid = row["request_id"]
        raw = (args.suite / row["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"Request changed for {rid}")
        start = time.monotonic()
        cif = predict(json.loads(raw), builder, model, args.esmc is not None)
        with (args.output / (rid + ".cif")).open("x") as stream:
            stream.write(cif)
        print(rid, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
