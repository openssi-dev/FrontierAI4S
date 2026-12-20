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
