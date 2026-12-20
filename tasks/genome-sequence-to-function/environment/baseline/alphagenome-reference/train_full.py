"""Train the full-resolution starter from scratch on human FOLD_0 data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import math
import os
import random
import time

import torch
import torch.distributed as dist
from torch.nn import functional as F

from full_model import FullModel, TrainRMS
from reference.alphagenome_50m.dataset import AlphaGenomeDataset
from reference.alphagenome_50m.train_eval import _to_device, _model_inputs, _losses


def prefetched_samples(data, order):
    def load(index):
        shard = data.root / data.rows.iloc[index].target_shard
        if not shard.exists() and not shard.with_suffix(".zarr.zip").exists():
            raise FileNotFoundError(shard)
        return data[index]

    if not order:
        return
    with ThreadPoolExecutor(max_workers=1) as reader:
        future = reader.submit(load, order[0])
        for step in range(len(order)):
            sample = future.result()
            if step + 1 < len(order):
                future = reader.submit(load, order[step + 1])
            yield step, sample


def synchronize_statistics(model, active):
    stats = [m.running_var for m in model.modules() if isinstance(m, TrainRMS)]
    packed = torch.cat(stats)
    if dist.get_rank() >= active:
        packed.zero_()
    dist.all_reduce(packed)
    packed.div_(active)
    for dest, value in zip(stats, packed.split([v.numel() for v in stats])):
        dest.copy_(value)


@torch.no_grad()
def validation_probe(model, dataset, device, step, rank, world):
    """Fixed development windows. The full score uses only submitted predictions."""
    model.eval()
    totals = torch.zeros(3, device=device)
    for i in range(rank, min(len(dataset), 24), world):
        sample = _to_device(dataset[i], device)
        inputs, target, valid = _model_inputs(sample)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(**inputs, step=None)
            losses = _losses(outputs, sample, target, valid)
        sites = outputs["splice_sites"][0]
        top = sites.topk(512, dim=0).indices
        totals[0] += losses["total"]
        totals[1] += sample["splice_sites"].gather(0, top).sum()
        totals[2] += sample["splice_sites"].sum()
    if world > 1:
        dist.all_reduce(totals)
    if not torch.isfinite(totals).all():
        raise ValueError("Nonfinite validation")
    if rank == 0:
        print(json.dumps(dict(validation_at=step, windows=min(len(dataset), 24),
                              teacher_forced_loss=totals[0].item()/min(len(dataset), 24),
                              center_micro_recall_512=(totals[1]/totals[2].clamp_min(1)).item())), flush=True)
    model.train()


def train(args):
    torch.manual_seed(args.seed)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl")
    data = AlphaGenomeDataset(args.data, "train", max_open_parts=2)
    model = FullModel().to(device)
    if args.cache_encoder:
        model.net.encoder.gradient_checkpointing = False
    if rank == 0:
        print(torch.cuda.get_device_name(), world, len(data),
              sum(p.numel() for p in model.parameters()), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True)
    args.output.mkdir(exist_ok=True, parents=True)
    checkpoint = args.output / "latest.pt"
    start = 0
    source = checkpoint if checkpoint.exists() else args.resume
    updates = 0
    if source is not None:
        saved = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
        if saved.get("architecture") != "alphagenome-full" or saved.get("seed", 42) != args.seed:
            raise ValueError("Incompatible checkpoint or sample order")
        updates = saved.get("updates", saved["step"])
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["step"]
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["gpu_rng"])
        del saved

    order = []
    rng = random.Random(args.seed)
    # Shuffle windows inside each shard for bounded random-access I/O.
    for indices in data.rows.groupby("target_shard", sort=True).indices.values():
        group = list(map(int, indices))
        rng.shuffle(group)
        order.extend(group)
    steps = args.steps if args.steps is not None else len(order)
    if steps < start or steps <= 0 or args.save_every <= 0 or args.validate_every < 0:
        raise ValueError("Check the sample limit, checkpoint offset and reporting intervals")
    network = model
    if world > 1:
        network = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[device.index], broadcast_buffers=False,
            gradient_as_bucket_view=True, static_graph=True, bucket_cap_mb=64)
    if args.validate_every:
        validation = AlphaGenomeDataset(args.data, "valid", max_open_parts=3)
        validation_probe(model, validation, device, start, rank, world)
    if rank == 0:
        print("Starting at", start, "of", steps, "windows", flush=True)
    # Every rank starts from the checkpoint's absolute sample offset.
    local_order = [
        order[min(i + rank, steps - 1) % len(order)] for i in range(start, steps, world)
    ]
    before = time.monotonic()
    for local_step, batch in prefetched_samples(data, local_order):
        step = start + local_step * world
        active = min(world, steps - step)
        seen = step + active
        index = local_order[local_step]
        sample = _to_device(batch, device)
        inputs, target, valid = _model_inputs(sample)
        optimizer.zero_grad(set_to_none=True)
        rate = args.lr * min(1., (step + 1) / 250)
        if args.decay_from is not None and step >= args.decay_from:
            fraction = (step - args.decay_from) / (steps - args.decay_from)
            rate *= 0.55 + 0.45 * math.cos(math.pi * fraction)
        optimizer.param_groups[0]["lr"] = rate
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = network(**inputs, step=step)
            losses = _losses(outputs, sample, target, valid)
            # Account for rare positives in the four marginal site tasks.
            losses["splice_sites"] = F.binary_cross_entropy_with_logits(
                outputs["splice_sites"], sample["splice_sites"][None],
                pos_weight=outputs["splice_sites"].new_tensor(100.))
            losses["total"] = torch.stack([v for k, v in losses.items() if k != "total"]).mean()
        weight = world / active if rank < active else 0.
        (losses["total"] * weight).backward()
        if world > 1:
            synchronize_statistics(model, active)
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        updates += 1
        if local_step < 5 or updates % 20 == 0 or seen == steps:
            values = torch.stack(list(losses.values())).detach() * weight
            if world > 1:
                dist.all_reduce(values, op=dist.ReduceOp.AVG)
            report = dict(zip(losses, values.tolist()))
            if rank == 0:
                print(json.dumps(dict(step=seen, updates=updates, example=index, grad=grad.item(),
                                      peak_gib=torch.cuda.max_memory_allocated()/2**30,
                                      seconds=time.monotonic()-before, lr=rate, **report)), flush=True)
        del losses, outputs, sample, inputs
        if args.validate_every and (updates % args.validate_every == 0 or seen == steps):
            validation_probe(model, validation, device, seen, rank, world)
        if updates % args.save_every == 0 or seen == steps:
            if rank == 0:
                payload = dict(architecture="alphagenome-full", model=model.state_dict(),
                               optimizer=optimizer.state_dict(), step=seen, updates=updates, seed=args.seed,
                               cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state())
                torch.save(payload, checkpoint.with_suffix(".tmp"))
                checkpoint.with_suffix(".tmp").replace(checkpoint)
            if world > 1:
                dist.barrier()
        before = time.monotonic()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--cache-encoder", action="store_true")
    parser.add_argument("--decay-from", type=int)
    parser.add_argument("--validate-every", type=int, default=0)
    train(parser.parse_args())
