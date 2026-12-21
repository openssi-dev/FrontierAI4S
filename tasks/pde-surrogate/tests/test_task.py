"""Check corpus membership, observation scoring and isolation of feedback."""
from collections import Counter
import math

import h5py
import numpy as np
import pytest

import feedback
import main_verifier
import score
from dataset import LOCK, role_manifest
from files import hash_file, read_json, write_json
from prepare_evaluation import simulation_plans


def test_corpus_and_simulation_splits():
    lock = read_json(LOCK)
    training = LOCK.with_name("training.lock.json")
    assert hash_file(training) == lock["training"]["sha256"]
    sources = read_json(training)["files"]
    assert len(sources) == 122
    assert len({item["dataset"] for item in sources}) == 19
    assert sum(item["trajectories"][1] - item["trajectories"][0] for item in sources) == 10115
    assert len(set((lock["coverage"]["simulation"] | lock["coverage"]["experiment"]).values())) == 12
    plans, files = simulation_plans(lock)
    assert len(files) == 89
    for role, num, exp in (("validation", 465, 19), ("test", 735, 15), ("test_long", 220, 0)):
        assert len(plans[role]) == num
        info = lock["roles"][role]
        assert Counter(row["dataset"] for row in plans[role]) == info["dataset_counts"]
        assert sum(info["experimental_counts"].values()) == exp
        assert set(info["dataset_counts"]).isdisjoint(lock["coverage"]["experiment"])


def test_validation_rejects_a_held_out_role(tmp_path):
    plans, _ = simulation_plans(read_json(LOCK))
    (tmp_path / "simulation").mkdir()
    (tmp_path / "experiment").mkdir()
    write_json(tmp_path / "manifest.json", {"schema": "frontier-hybrid-evaluation/v1", "role": "test",
                                          "simulation_cases": plans["test"]})
    with pytest.raises(ValueError, match="validation"):
        role_manifest(tmp_path, "validation")


def score_fixture(tmp_path, target, predicted, *, mask=None):
    inputs, truth, outputs = (tmp_path / name for name in ("input", "truth", "output"))
    for directory in (inputs, truth, outputs):
        (directory / "cases").mkdir(parents=True)
    cases = [{"case_id": "a", "dataset": "ape2d/kdv"}]
    write_json(inputs / "index.json", {"contract": score.CONTRACT, "cases": cases})
    with h5py.File(truth / "cases/a.h5", "w") as file:
        file["target"] = target
        file.attrs["fields"] = ["Elevation"]
        if mask is not None:
            file["target_valid"] = mask
    if predicted is not None:
        with h5py.File(outputs / "cases/a.h5", "w") as file:
            file["prediction"] = predicted
    return inputs, truth, outputs


def test_spatial_mask_retains_canonical_variance_and_epsilon(tmp_path):
    target = np.array([0.001, 0.003, 5.]).reshape(1, 1, 3, 1)
    prediction = np.array([0.002, 0.004, -5.]).reshape(target.shape)
    valid = np.array([True, True, False]).reshape(1, 3, 1)
    folders = score_fixture(tmp_path, target, prediction, mask=valid)
    report = score.score(*folders, observed_metrics=main_verifier.observed_metrics)
    expected = math.sqrt(1e-6 / (2e-6 + 1e-7))
    assert report["datasets"]["ape2d/kdv"]["vrmse"] == pytest.approx(expected)
    assert report["reward"] == pytest.approx((1 - math.log10(expected)) / 3)
    fully_observed = np.ones_like(valid)
    with h5py.File(folders[1] / "cases/a.h5", "r+") as file:
        file["target_valid"][:] = fully_observed
    assert score.score(*folders, observed_metrics=main_verifier.observed_metrics) == score.score(*folders)


def test_missing_prediction_stays_in_the_denominator(tmp_path):
    folders = score_fixture(tmp_path, np.ones((2, 1, 5, 1)), None)
    report = score.score(*folders)
    assert report["n_cases"] == report["n_failed"] == 1
    assert report["mean_vrmse"] == 10.0 and report["reward"] == 0.0
    assert score.reward_from_vrmse(0.01) == 1
    assert score.reward_from_vrmse(0.1) == pytest.approx(2/3)


def test_verifier_emits_only_the_canonical_reward_aliases(tmp_path, monkeypatch):
    root = tmp_path / "private"
    root.mkdir()

    def stage(_, inputs, truth, role):
        truth.mkdir()
        write_json(truth / "provenance.json", {"a": {"recording": "trajectory"}})
        return [{"case_id": "a", "dataset": "ape2d/burgers"}]

    def incomplete(_, inputs, outputs, *args):
        inputs.mkdir()
        outputs.mkdir()
        return 1, 0.0, "fixture"

    monkeypatch.setattr(main_verifier, "seal", lambda *_: "sealed")
    monkeypatch.setattr(main_verifier, "stage", stage)
    monkeypatch.setattr(main_verifier, "stage_batch", lambda *_: None)
    monkeypatch.setattr(main_verifier, "run_call", incomplete)
    monkeypatch.setattr(main_verifier, "score", lambda *_: {
        "score": 0.4, "reward": 0.4, "n_failed": 1, "offline": {"cases": 1},
    })
    output = tmp_path / "report"
    report = main_verifier.verify(tmp_path / "package", root, output)
    assert report["offline"] == {"cases": 1}
    assert not report["determinism_passed"]
    assert read_json(output / "reward.json") == {"score": 0.4, "reward": 0.4}


def test_training_provenance():
    student = {"contract": score.CONTRACT, "context_frames": 4, "pretrained_assets": [],
               "parameter_updates": "none", "method": "learned", "sources_used": ["original_train"],
               "training_lock_sha256": hash_file(LOCK.with_name("training.lock.json"))}
    main_verifier.eligible(student)
    with pytest.raises(ValueError, match="canonical simulation"):
        main_verifier.eligible({**student, "sources_used": ["real_train"]})


def test_validation_feedback_is_one_rounded_reward(tmp_path, monkeypatch):
    queue, data, ledger = (tmp_path / name for name in ("queue", "validation", "ledger"))
    for path in (queue / "inbox", queue / "responses", data):
        path.mkdir(parents=True)
    (queue / "responses" / "enabled").touch()
    write_json(data / "manifest.json", {})
    requests = ("a" * 32, "b" * 32)
    for request in requests:
        (queue / "inbox" / request).mkdir()
    monkeypatch.setattr(feedback, "role_manifest", lambda *_: None)
    monkeypatch.setattr(feedback, "seal", lambda *_: "sealed")
    calls = []

    def verify(_, source, __, *, role, timeout):
        calls.append((source, role))
        return {"determinism_passed": True, "n_failed": 0, "reward": 0.3216, "offline": {"private": 2}}

    monkeypatch.setattr(feedback, "verify", verify)
    feedback.serve(queue, data, ledger, once=True)
    assert calls == [(data, "validation")]
    for request in requests:
        assert read_json(queue / "responses" / (request + ".json")) == {
            "status": "scored", "reward": 0.322, "remaining": 4}
