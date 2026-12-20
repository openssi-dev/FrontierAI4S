"""CPU structural checks against the pinned PyTorch port of AlphaGenome v1."""
import torch
from alphagenome_pytorch.config import DtypePolicy

from full_model import FullModel, TrainRMS


def test_reference_normalization():
    layer = TrainRMS(2)
    layer.collect = True
    x = torch.tensor([[[2., 4.], [6., 8.]]], requires_grad=True)
    normalized = layer(x)
    variance = x.detach().square().mean(dim=(0, 2))
    torch.testing.assert_close(layer.running_var, 0.9 + 0.1 * variance)
    normalized.sum().backward()
    expected = torch.rsqrt(variance + layer.eps).view(1, 2, 1).expand_as(x)
    torch.testing.assert_close(x.grad, expected)


@torch.no_grad()
def test_no_periodic_decoder_and_sparse_head_parity():
    torch.manual_seed(7)
    model = FullModel().eval()
    net = model.net
    net.dtype_policy = DtypePolicy.default()
    assert len(net.tower.blocks) == 9
    assert [i for i, block in enumerate(net.tower.blocks)
            if block["pair_update"] is not None] == [0, 2, 4, 6, 8]
    assert net.decoder.bin_sizes == [64, 32, 16, 8, 4, 2, 1]
    dna = torch.nn.functional.one_hot(torch.randint(4, (1, 4096)), 4).float()
    base, bins, pair, _ = net._compute_embeddings_ncl(dna, model.human)
    assert base.shape == (1, 1536, 4096)
    assert bins.shape == (1, 3072, 32)
    assert pair.shape == (1, 2, 2, 128)
    logits = model.logits(base)
    assert torch.isfinite(logits).all()
    assert not torch.equal(logits[:, :128], logits[:, 128:256])
    probabilities = net.splice_sites_classification_head(base, model.human)["probs"]
    torch.testing.assert_close(logits.sigmoid(), probabilities[..., :4])
    positions = torch.arange(16).view(1, 4, 4)
    reference = net.splice_sites_junction_head(base, model.human, positions, channels_last=False)
    # The port rounds projected factors to BF16 before the bilinear product.
    # Verify the sparse projection in FP32 separately from the final rounded counts.
    conv = net.splice_sites_junction_head.conv
    projected = conv(base, model.human).index_select(2, positions.flatten())
    sparse = conv(base.index_select(2, positions.flatten()), model.human)
    torch.testing.assert_close(sparse, projected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(model.junctions(base, positions), reference["pred_counts"],
                               rtol=1e-3, atol=1e-3)
