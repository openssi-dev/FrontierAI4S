"""Inference-only audit of the pinned HIPPIE split with frozen ESM-2 embeddings."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

import torch
from torch.nn.functional import normalize
from transformers import EsmModel, EsmTokenizer

ROOT = Path(__file__).resolve().parents[1]
SPLITS = json.loads((ROOT / "environment/data/hippie-splits.json").read_text())
WEIGHTS = "a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0"


def check(path, expected):
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected digest for {path.name}")


def read(root, view, prefix=""):
    name = prefix + "human_ppi.jsonl"
    path = root / view / name
    check(path, SPLITS[view][name])
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def sequences(rows):
    return {s for row in rows for s in row["features"].values()}


def encode(directory, groups):
    check(directory / "model.safetensors", WEIGHTS)
    tokenizer = EsmTokenizer.from_pretrained(directory, local_files_only=True)
    model = EsmModel.from_pretrained(directory, local_files_only=True, use_safetensors=True,
                                     add_pooling_layer=False, torch_dtype=torch.bfloat16).eval().cuda()
    for group in groups:
        seqs = sorted(group, key=lambda s: (len(s), s))
        chunks = []
        for start in range(0, len(seqs), 8):
            batch = seqs[start:start + 8]
            tokens = tokenizer(batch, return_tensors="pt", padding=True,
                               truncation=True, max_length=1024).to("cuda")
            hidden = model(**tokens).last_hidden_state
            lengths = tokens.attention_mask.sum(1) - 2
            mask = torch.arange(hidden.shape[1], device="cuda")[None, :]
            mask = (mask > 0) & (mask <= lengths[:, None])
            chunks.append((hidden.float() * mask[:, :, None]).sum(1) / lengths[:, None])
            if start % 800 == 0:
                print(start, "/", len(seqs), flush=True)
        yield seqs, torch.cat(chunks).cpu()


def pairs(rows, seqs):
    ids = {seq: i for i, seq in enumerate(seqs)}
    return torch.tensor([[ids[r["features"][k]] for k in ("sequence_a", "sequence_b")]
                         for r in rows], device="cuda").T


def candidates(bank, query, reverse=False, choice=None):
    # A nonparametric lookup in labeled fit pairs. No optimizer or fitted weights.
    fit_vectors, (u, v), labels = bank
    vectors, (a, b) = query
    if reverse:
        a, b = b, a
    if choice in (None, "cosine"):
        yield "cosine", (vectors[a] * vectors[b]).sum(1).cpu()
    if choice == "cosine":
        return
    sim = vectors @ fit_vectors.T
    counts = [16, 128, 1024] if choice is None else [int(choice)]
    batches = []
    for x, y in zip(a.split(128), b.split(128)):
        # Compare unordered pairs in both alignments.
        direct = sim[x[:, None], u] + sim[y[:, None], v]
        swapped = sim[x[:, None], v] + sim[y[:, None], u]
        neighbors = torch.maximum(direct, swapped).topk(max(counts)).indices
        batches.append(labels[neighbors].cpu())
    votes = torch.cat(batches)
    for k in counts:
        yield str(k), votes[:, :k].mean(1)


def select(bank, tune, labels):
    best = None
    for name, values in candidates(bank, tune):
        # Thresholds between distinct tune scores only. Predict positive above threshold.
        scores, order = values.double().sort()
        y = labels[order].double()
        ba = 0.5 * ((1 - y).cumsum(0) / (1 - y).sum() + 1 - y.cumsum(0) / y.sum())
        cut = ba[:-1].masked_fill(scores[:-1] == scores[1:], -1).argmax()
        threshold = (scores[cut] + scores[cut + 1]).item() / 2
        print("tune", name, threshold, ba[cut].item(), flush=True)
        if best is None or ba[cut] > best[0]:
            best = ba[cut].item(), name, threshold
    return best


@torch.inference_mode()
def replay(data, directory):
    fit, tune = [read(data, "public/development", s + "/") for s in ("fit", "tune")]
    test = read(data, "public/verifier")
    groups = [sequences(rows) for rows in (fit, tune, test)]
    if sum(map(len, groups)) != len(set.union(*groups)):
        raise ValueError("Human PPI sequence overlap")
    encoded = list(encode(directory, groups))
    mean = encoded[0][1].mean(0)
    bank, dev, query = [
        (normalize((v - mean).cuda()), pairs(rows, seqs))
        for rows, (seqs, v) in zip((fit, tune, test), encoded, strict=True)
    ]
    bank += (torch.tensor([r["label"] for r in fit], device="cuda", dtype=torch.float32),)
    _, choice, threshold = select(bank, dev, torch.tensor([r["label"] for r in tune]))
    print("selected", choice, threshold, flush=True)
    outputs = []
    for reverse in (False, True):
        _, scores = next(candidates(bank, query, reverse, choice))
        p = torch.sigmoid(scores.double() - threshold).tolist()
        outputs.append({r["example_id"]: {"scores": [1 - x, x]} for r, x in zip(test, p, strict=True)})
    truth = {r["example_id"]: r["label"] for r in read(data, "private")}
    grader = runpy.run_path(str(ROOT / "tests/metrics.py"))
    result = grader["score_task"]("human_ppi", truth, outputs[0], found_swapped=outputs[1])
    if outputs[0] != outputs[1] or not result["symmetric_ppi"]:
        raise ValueError("Asymmetric prediction")
    counts = [[0, 0], [0, 0]]
    for key, label in truth.items():
        counts[label][int(outputs[0][key]["scores"][1] > 0.5)] += 1
    print("confusion", counts, "BA", result["balanced_accuracy"], "skill", result["skill"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    replay(args.data, args.checkpoint)
