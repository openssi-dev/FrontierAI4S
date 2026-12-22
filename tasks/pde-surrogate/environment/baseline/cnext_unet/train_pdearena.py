"""Train The Well's CNextU-net on converted PDEArena windows with torchrun."""
import argparse
import json
import math
import os
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.distributed as dist
import yaml
from the_well.benchmark.models import UNetConvNext
from torch.nn.parallel import DistributedDataParallel


def windows(directory, stats):
    # Keep one copy of each normalized frame in host RAM per worker. Windows share storage.
    files = sorted(directory.glob("*.hdf5"))
    if not files:
        raise ValueError(f"No converted data in {directory}")
    frames = []
    for path in files:
        with h5py.File(path) as f:
            scalar = f["t0_fields/u"][:]
            velocity = f["t1_fields/velocity"][:]
        batch = np.empty((*scalar.shape[:2], 3, *scalar.shape[2:]), dtype=np.float32)
        batch[:, :, 0] = scalar
        batch[:, :, 1:] = velocity.transpose(0, 1, 4, 2, 3)
        for key, op in (("mean", np.subtract), ("std", np.divide)):
            values = stats[key]
            op(batch, np.array([values["u"], *values["velocity"]])[:, None, None], out=batch)
        frames.append(torch.from_numpy(batch))
    return torch.cat(frames).unfold(1, 5, 1).movedim(-1, 2)


def epoch(model, data, batch_size, device, optimizer=None, seed=0):
    training = optimizer is not None
    model.train(training)
    count = data.shape[0] * data.shape[1]
    order = torch.arange(count)
    if training:
        order = torch.randperm(count, generator=torch.Generator().manual_seed(seed))
    total = torch.zeros((), device=device, dtype=torch.float64)
    world = dist.get_world_size()
    for step, indices in enumerate(order.split(batch_size)):
        local = indices[dist.get_rank()::world]
        # Every rank must join backward even for a short final batch.
        selected = local if len(local) else indices[:1]
        sample = data[selected // data.shape[1], selected % data.shape[1]].to(device)
        with torch.set_grad_enabled(training), torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(sample[:, :4].flatten(1, 2))
            loss = torch.nn.functional.mse_loss(prediction, sample[:, 4])
        if training:
            optimizer.zero_grad(set_to_none=True)
            (loss * (world * len(local) / len(indices))).backward()
            optimizer.step()
        total += loss.detach() * len(local)
        if training and dist.get_rank() == 0 and step % 100 == 0:
            print(f"epoch={seed} step={step + 1}/{math.ceil(count / batch_size)} rank0_mse={loss.item():.6g}", flush=True)
    dist.all_reduce(total)
    value = total.item() / count
    if not math.isfinite(value):
        raise ValueError("Non-finite epoch loss")
    return value


def save(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train(args, device):
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    stats = yaml.safe_load((args.data / "stats.yaml").read_text())
    training = windows(args.data / "data/train", stats)
    validation = windows(args.data / "data/valid", stats)
    network = UNetConvNext(dim_in=12, dim_out=3, n_spatial_dims=2, spatial_resolution=(128, 128),
                           init_features=42, blocks_per_stage=2).to(device)
    # The fixed architecture leaves some parameters unused on every forward.
    model = DistributedDataParallel(network, device_ids=[device.index], static_graph=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-4)
    start, best = 1, math.inf
    latest = args.out / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["epochs"] != args.epochs or state["batch"] != args.batch:
            raise ValueError("Resume requires the original schedule and batch size")
        network.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        start, best = state["epoch"] + 1, state["best"]
        del state
    print(f"rank={dist.get_rank()} device={device} train={training.shape} valid={validation.shape}", flush=True)
    for number in range(start, args.epochs + 1):
        started = time.monotonic()
        if number <= 5:
            lr = 0.001 + 0.009 * (number - 1) / 4
        else:
            lr = 0.001 + 0.0045 * (1 + math.cos(math.pi * (number - 5) / (args.epochs - 5)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        loss = epoch(model, training, args.batch, device, optimizer, number)
        valid = epoch(model, validation, args.batch, device)
        if dist.get_rank() == 0:
            record = dict(epoch=number, train_mse=loss, valid_mse=valid, lr=lr,
                          seconds=round(time.monotonic() - started, 2))
            print(json.dumps(record), flush=True)
            if valid < best:
                best = valid
                save(args.out / "best.pt", dict(model_state_dict=network.state_dict(), **record))
            save(latest, dict(model_state_dict=network.state_dict(), optimizer=optimizer.state_dict(),
                              best=best, epochs=args.epochs, batch=args.batch, **record))
        dist.barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=64, help="Global batch size")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        train(args, device)
    finally:
        dist.destroy_process_group()
