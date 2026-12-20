"""Build supervised model inputs and compute the eleven family losses."""
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from dataset import DENSE_FAMILIES


def _to_device(value, device: torch.device):
    if isinstance(value, Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    return value


def _match_coordinate_queries(
    scoring: dict[str, Tensor], positions: Tensor, track_halves: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Match trusted coordinate queries to typed position axes like the grader."""
    device = positions.device
    tracks = scoring["track"]
    halves = track_halves[tracks]
    queries = torch.zeros((len(tracks), 3), dtype=torch.int64, device=device)
    queries[:, 2] = tracks
    valid = scoring["valid"].clone()
    missing = torch.ones(len(tracks), dtype=torch.bool, device=device)
    position_rows = positions.detach().cpu().numpy()
    halves_cpu = halves.detach().cpu().numpy()
    donors_cpu = scoring["donor_position"].detach().cpu().numpy()
    acceptors_cpu = scoring["acceptor_position"].detach().cpu().numpy()
    valid_indices = np.flatnonzero(valid.detach().cpu().numpy())
    lookups = [
        {int(coordinate): index for index, coordinate in enumerate(axis) if coordinate >= 0}
        for axis in position_rows
    ]
    for index in valid_indices:
        half = int(halves_cpu[index])
        row = lookups[2 * half].get(int(donors_cpu[index]))
        column = lookups[2 * half + 1].get(int(acceptors_cpu[index]))
        if row is not None and column is not None:
            queries[index, 0] = row
            queries[index, 1] = column
            missing[index] = False
    return queries.unsqueeze(0), valid, missing


def _model_inputs(sample: dict) -> tuple[dict, Tensor, Tensor]:
    queries, query_valid, missing = _match_coordinate_queries(
        sample["junction_scoring"],
        sample["site_positions"],
        sample["junction_track_halves"],
    )
    if (query_valid & missing).any():
        raise ValueError("trusted scoring coordinates do not match target positions")
    junction_target = torch.asinh(
        sample["junction_scoring"]["target_value"]
    ).unsqueeze(0)
    return {
        "dna": sample["dna"].unsqueeze(0),
        "usage_positions": sample["usage_positions"].unsqueeze(0),
        "junction_site_positions": sample["site_positions"].unsqueeze(0),
        "junction_queries": queries,
    }, junction_target, query_valid


def _losses(outputs: dict[str, Tensor], sample: dict, junction_target: Tensor,
            junction_valid: Tensor, *, site_weight=None) -> dict[str, Tensor]:
    losses = {}
    for family in DENSE_FAMILIES:
        target = torch.asinh(sample["dense"][family]["values"]).unsqueeze(0)
        mask = sample["dense"][family]["mask"].unsqueeze(0)
        residual = torch.where(mask, outputs[family] - target, 0.0)
        losses[family] = residual.square().sum() / mask.sum().clamp_min(1)
    losses["splice_sites"] = F.binary_cross_entropy_with_logits(
        outputs["splice_sites"], sample["splice_sites"].unsqueeze(0),
        pos_weight=site_weight,
    )
    usage_target = torch.asinh(sample["splice_usage"]["values"]).unsqueeze(0)
    usage_mask = sample["splice_usage"]["mask"].unsqueeze(0)
    usage_residual = torch.where(usage_mask, outputs["splice_usage"] - usage_target, 0.0)
    losses["splice_usage"] = usage_residual.square().sum() / usage_mask.sum().clamp_min(1)
    junction_residual = outputs["junctions"][0] - junction_target[0]
    losses["junctions"] = (
        junction_residual[junction_valid].square().mean()
        if junction_valid.any() else junction_residual.sum() * 0
    )
    contact_target = torch.asinh(sample["contact_maps"]).unsqueeze(0)
    contact_mask = sample["contact_map_mask"].unsqueeze(0)
    contact_residual = torch.where(
        contact_mask, outputs["contact_maps"] - contact_target, 0.0
    )
    losses["contact_maps"] = contact_residual.square().sum() / contact_mask.sum().clamp_min(1)
    losses["total"] = torch.stack(list(losses.values())).mean()
    return losses
