"""Strict checkpoint handling and coordinate selection for exported predictions."""
import os

import pytest
import torch

from model import load_model
from predict import select_junction_positions


def test_reject_unrecognized_architecture(tmp_path):
    path = tmp_path / "checkpoint.pt"
    torch.save({"model": {}}, path)
    with pytest.raises(ValueError, match="alphagenome-full"):
        load_model(path, "cpu")


def test_select_sites_per_channel_in_coordinate_order():
    logits = torch.tensor([[[4., 1., 2., 0.],
                            [1., 5., 3., 2.],
                            [3., 4., 1., 5.],
                            [2., 2., 4., 4.]]])
    assert select_junction_positions(logits, 2).tolist() == [
        [[0, 2], [1, 2], [1, 3], [2, 3]]
    ]
    assert select_junction_positions(logits, 5).tolist() == [[[0, 1, 2, 3, -1]] * 4]


@pytest.mark.skipif(not os.getenv("STARTER_CHECKPOINT") or not os.getenv("STARTER_EXPORT"),
                    reason="requires a training checkpoint and its exported weights")
def test_export_preserves_every_parameter_and_buffer():
    source = load_model(os.environ["STARTER_CHECKPOINT"], "cpu")
    exported = load_model(os.environ["STARTER_EXPORT"], "cpu")
    assert not source.training and not exported.training
    assert sum(p.numel() for p in source.parameters()) == 450_452_613
    expected, actual = source.state_dict(), exported.state_dict()
    assert expected.keys() == actual.keys()
    for name, tensor in expected.items():
        assert tensor.dtype == actual[name].dtype, name
        assert torch.equal(tensor, actual[name]), name
