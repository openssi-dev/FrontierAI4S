"""Full-resolution AlphaGenome for the human benchmark's supervised outputs."""
import torch
from torch import nn
from alphagenome_pytorch import AlphaGenome
from alphagenome_pytorch.config import DtypePolicy
from alphagenome_pytorch.layers import RMSBatchNorm

from prediction_contract import DENSE_TRACKS

INPUT = 1_048_576
TARGET = 196_608
START = (INPUT - TARGET) // 2
CENTER = slice(START, START + TARGET)
BINS = slice(START // 128, (START + TARGET) // 128)


class TrainRMS(RMSBatchNorm):
    """The inference port only reads running statistics. Estimate them during training."""

    def forward(self, x):
        channel = x.ndim - 1 if self.channels_last else 1
        axes = tuple(i for i in range(x.ndim) if i != channel)
        shape = [1] * x.ndim
        shape[channel] = -1
        if self.training:
            rms = torch.linalg.vector_norm(x.detach(), dim=axes, dtype=torch.float32)
            variance = rms.square() / (x.numel() // self.num_features)
            if self.collect:
                self.running_var.lerp_(variance, 0.1)
        else:
            variance = self.running_var
        scale = self.weight.to(x.dtype) * torch.rsqrt(variance + self.eps).to(x.dtype)
        return torch.addcmul(self.bias.to(x.dtype).view(shape), x, scale.view(shape))


class FullModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = AlphaGenome(gradient_checkpointing=True, dtype_policy=DtypePolicy.mixed_precision())
        for block in self.net.decoder.up_blocks:
            nn.init.constant_(block.residual_scale, 0.1)
        for module in self.net.modules():
            for name, child in module.named_children():
                if isinstance(child, RMSBatchNorm):
                    norm = TrainRMS(child.num_features, eps=child.eps, channels_last=child.channels_last)
                    norm.collect = False
                    setattr(module, name, norm)
        self.register_buffer("human", torch.zeros(1, dtype=torch.long), persistent=False)
        self.register_buffer("triangle", torch.triu_indices(512, 512), persistent=False)

    def embeddings(self, dna, step=None, sites=True):
        # Suppress duplicate running-stat updates on checkpoint recomputation.
        norms = [m for m in self.modules() if isinstance(m, TrainRMS)]
        for norm in norms:
            norm.collect = step is not None
        base, bins, pair, _ = self.net._compute_embeddings_ncl(
            dna, self.human.expand(len(dna)), resolutions=None if sites else (128,))
        for norm in norms:
            norm.collect = False
        return base, bins[:, :, BINS], pair

    def dense(self, bins, family):
        head = self.net.heads[family]
        values = head({128: bins}, self.human.expand(len(bins)), return_scaled=True)[128]
        return values[..., :DENSE_TRACKS[family]].float()

    def logits(self, base):
        logits = self.net.splice_sites_classification_head(base, self.human.expand(len(base)))["logits"].float()
        # Convert the categorical head to four marginal logits for the v4 wire format.
        return torch.stack([logits[..., i] - torch.logsumexp(
            logits[..., [j for j in range(5) if j != i]], dim=-1) for i in range(4)], dim=-1)

    def usage(self, base, positions):
        selected = base.index_select(2, positions.clamp_min(0) + START)
        usage = self.net.splice_sites_usage_head(selected, self.human)["predictions"]
        return torch.asinh(usage.float())

    def junctions(self, base, positions):
        head = self.net.splice_sites_junction_head
        selected = base.index_select(2, positions.flatten().clamp_min(0))
        projected = head.conv(selected, self.human).chunk(4, dim=2)
        counts, _ = head._predict_from_sparse_logits(*projected, positions, self.human)
        return counts

    def contact(self, pair):
        contact = self.net.contact_maps_head(pair, self.human)
        row, col = self.triangle
        return contact[:, row, col].float()

    def forward(self, dna, usage_positions, junction_site_positions, junction_queries, step):
        base, bins, pair = self.embeddings(dna, step)
        out = {name: self.dense(bins, name) for name in DENSE_TRACKS}
        out["splice_sites"] = self.logits(base[:, :, CENTER])
        out["splice_usage"] = self.usage(base, usage_positions[0])
        junction = self.junctions(base, junction_site_positions)
        row, col, track = junction_queries[0].unbind(-1)
        out["junctions"] = torch.asinh(junction[:, row, col, track].float())
        out["contact_maps"] = self.contact(pair)
        return out


def load_model(checkpoint, device):
    """Load either a full training checkpoint or its inference-only export."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("architecture") != "alphagenome-full":
        raise ValueError("Expected an alphagenome-full checkpoint")
    model = FullModel()
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval()
