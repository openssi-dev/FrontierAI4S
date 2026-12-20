import torch

from losses import _match_coordinate_queries, _model_inputs


def test_training_matches_the_complete_release_scoring_part():
    positions = torch.full((4, 512), -1, dtype=torch.int64)
    positions[0, 17], positions[1, 19] = 1017, 2019
    count = 8_193
    scoring = {
        "donor_position": torch.full((count,), -1, dtype=torch.int64),
        "acceptor_position": torch.full((count,), -1, dtype=torch.int64),
        "track": torch.zeros(count, dtype=torch.int64),
        "target_value": torch.zeros(count),
        "valid": torch.zeros(count, dtype=torch.bool),
    }
    scoring["donor_position"][-1] = 1017
    scoring["acceptor_position"][-1] = 2019
    scoring["target_value"][-1] = 7
    scoring["valid"][-1] = True
    queries, valid, missing = _match_coordinate_queries(
        scoring, positions, torch.zeros(734, dtype=torch.int64)
    )
    assert queries.shape == (1, count, 3)
    assert queries[0, -1].tolist() == [17, 19, 0]
    assert valid.sum().item() == 1
    assert not missing[-1]
    inputs, target, training_valid = _model_inputs({
        "dna": torch.zeros(8, 4),
        "usage_positions": torch.tensor([1]),
        "site_positions": positions,
        "junction_track_halves": torch.zeros(734, dtype=torch.int64),
        "junction_scoring": scoring,
    })
    assert inputs["junction_queries"].shape == (1, count, 3)
    assert training_valid.sum().item() == 1
    assert torch.isclose(target[0, -1], torch.asinh(torch.tensor(7.0)))


def test_site_weight_only_affects_positive_sites():
    from dataset import DENSE_FAMILIES
    from losses import _losses

    dense = {key: {"values": torch.zeros(1), "mask": torch.ones(1, dtype=torch.bool)}
             for key in DENSE_FAMILIES}
    sample = dict(dense=dense, splice_sites=torch.tensor([0., 1.]),
                  splice_usage=dense["atac"], contact_maps=torch.zeros(1),
                  contact_map_mask=torch.ones(1, dtype=torch.bool))
    outputs = {key: torch.zeros(1, 1) for key in (*dense, "contact_maps", "junctions", "splice_usage")}
    outputs["splice_sites"] = torch.zeros(1, 2)
    args = (outputs, sample, torch.zeros(1, 1), torch.tensor([False]))
    probe = _losses(*args)
    weighted = _losses(*args, site_weight=torch.tensor(100.))
    torch.testing.assert_close(weighted["splice_sites"], probe["splice_sites"] * 50.5)
    torch.testing.assert_close(weighted["total"], weighted["splice_sites"] / 11)
