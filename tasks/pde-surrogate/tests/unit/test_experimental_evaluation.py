"""Regression tests for the additive scoring and independent validation broker."""
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import pytest

import evaluate
from feedback import broker as feedback
from files import hash_file, read_json, write_json
from verifier.legacy import simulation_group, verify_report
from provenance import TRAINING_LOCK, validate_manifest
from score import CONTRACT, reward_from_vrmse, score


def test_canonical_windows_and_forecast_lengths(tmp_path):
    path = evaluate.DATA / "split.json"
    assert hash_file(path) == read_json(TRAINING_LOCK)["upstream_split_sha256"]
    split = read_json(path)
    assert sum(row["trajectories"][1] - row["trajectories"][0] for row in split["pools"]["train"]) == 10115
    assert len({r["dataset"] for r in split["pools"]["train"]}) == 19
    for role, n in (("test", 1085), ("test_long", 270)):
        cases = [r for r in split["cases"] if r["split"] == role]
        assert len({r["case_id"] for r in cases}) == n == len(cases)
        for row in cases:
            expected = 96 if role == "test_long" else split["n_steps_out"][row["source"].split("-")[0]]
            assert row["n_steps_out"] == expected
    val = tmp_path / "validation-cases.json"
    subprocess.run([sys.executable, str(evaluate.DATA.parent / "evaluation" / "make_valid_cases.py"),
                    "--manifest", str(path), "--out", str(val)], check=True)
    cases = read_json(val)["cases"]
    assert len(cases) == 585
    index = {"contract": CONTRACT, "cases": [
        {k: r[k] for k in ("case_id", "dataset", "n_steps_out")} for r in cases
    ]}
    idx = tmp_path / "index.json"
    idx.write_text(json.dumps(index, indent=1) + "\n")
    assert hash_file(idx) == read_json(evaluate.LOCK)["simulation_validation_index_sha256"]


def test_masked_metric_and_fifth_group(tmp_path):
    inp, truth, out = (tmp_path / name for name in ("input", "truth", "output"))
    for path in (inp, truth, out):
        (path / "cases").mkdir(parents=True)
    identifier = "experimental/ape2d/kdv"
    write_json(inp / "index.json", {"contract": CONTRACT, "cases": [{"case_id": "test", "dataset": identifier}]})
    with h5py.File(truth / "cases/test.h5", "w") as file:
        file["target"] = np.array([.001, .003, 100.]).reshape(1, 1, 3, 1)
        file["target_valid"] = np.array([True, True, False]).reshape(1, 3, 1)
        file.attrs["fields"] = ["Elevation"]
    with h5py.File(out / "cases/test.h5", "w") as file:
        file["prediction"] = np.array([.002, .004, -100.]).reshape(1, 1, 3, 1)
    exp = score(inp, truth, out, observed_metrics=evaluate.observed_metrics, group_for_dataset=lambda _: "experimental")
    assert exp["groups"]["experimental"]["vrmse"] == pytest.approx(np.sqrt(1e-6 / (2e-6 + 1e-7)))
    ver = {"reward": .4, "datasets": {"ape2d/kdv": {"n_cases": 10, "vrmse": 1.}}}
    combined = evaluate.published(ver, exp)
    assert combined["reward"] == .8 * .4 + .2 * exp["reward"]
    assert "ape2d/kdv" in combined["per_pde"]["simulation"]
    assert identifier in combined["per_pde"]["experimental"]


def test_historical_report_checks_cases_and_recomputes_score():
    manifest = read_json(evaluate.DATA / "split.json")
    by_dataset = defaultdict(int)
    cases = []
    for row in manifest["cases"]:
        if row["split"] != "test":
            continue
        cases.append(dict(case_id=row["case_id"], dataset=row["dataset"], failed=False, vrmse=1.,
                          vrmse_by_step=[1.] * row["n_steps_out"]))
        by_dataset[row["dataset"]] += 1
    groups = defaultdict(int)
    for name in by_dataset:
        groups[simulation_group(name)] += 1
    report = {"contract": CONTRACT, "n_cases": 1085, "n_failed": 0, "cases": cases,
              "datasets": {key: {"n_cases": value, "vrmse": 1.} for key, value in by_dataset.items()},
              "groups": {key: {"n_datasets": value, "vrmse": 1., "reward": reward_from_vrmse(1.)}
                         for key, value in groups.items()}, "reward": reward_from_vrmse(1.)}
    assert verify_report(report, manifest)["reward"] == 1/3
    with pytest.raises(ValueError, match="four-group"):
        verify_report(dict(report, reward=.9), manifest)
    cases[0]["case_id"] = "substituted"
    with pytest.raises(ValueError, match="complete canonical"):
        verify_report(report, manifest)


def test_new_manifest_requires_frozen_simulation_provenance():
    trained = {"contract": CONTRACT, "context_frames": 4, "pretrained_assets": [],
               "method": "learned", "parameter_updates": "none", "sources_used": ["original_train"],
               "training_lock_sha256": hash_file(TRAINING_LOCK)}
    validate_manifest(trained)
    with pytest.raises(ValueError, match="canonical simulation"):
        validate_manifest(dict(trained, sources_used=["experimental"]))
    del trained["training_lock_sha256"]
    with pytest.raises(ValueError, match="fingerprint"):
        validate_manifest(trained)


def test_wrapper_assigns_zero_to_invalid_new_package(tmp_path):
    package = tmp_path / "package"
    package.mkdir()
    (package / "infer.sh").write_text("exit 1\n")
    (package / "README.md").touch()
    (package / "model_manifest.json").write_text("{broken JSON")
    out = tmp_path / "output"
    args = evaluate.parser().parse_args(["--mode", "combined", "--submission", str(package),
                                         "--output", str(out)])
    report = evaluate.verify(args)
    assert report["reward"] == 0
    assert "invalid submission provenance" in report["rule_violation"]
    assert read_json(out / "reward.json") == {"score": 0, "reward": 0, "rule_violation": 1}


def test_uncapped_feedback_caches_duplicates_and_only_returns_reward(tmp_path, monkeypatch):
    queue, simulation, experiment, ledger = (tmp_path / name for name in ("queue", "sim", "exp", "ledger"))
    for folder in (queue / "inbox", queue / "responses", simulation / "input", experiment):
        folder.mkdir(parents=True)
    (queue / "responses" / "enabled").touch()
    write_json(simulation / "input" / "index.json", {})
    write_json(experiment / "manifest.json", {})
    lock = tmp_path / "lock.json"
    write_json(lock, {"simulation_validation_index_sha256": hash_file(simulation / "input" / "index.json"),
                      "roles": {"validation": {"experiment_sha256": hash_file(experiment / "manifest.json")}}})
    monkeypatch.setattr(evaluate, "LOCK", lock)
    requests = [f"{i:032x}" for i in range(8)]
    for i, name in enumerate(requests):
        root = queue / "inbox" / name
        root.mkdir()
        (root / "input").write_text(str(min(i, 6)))
    monkeypatch.setattr(feedback, "validate_submission", lambda path: None)
    calls = []

    def verify(args):
        assert args.split == "validation"
        calls.append((args.submission / "input").read_text())
        args.output.mkdir()
        result = {"determinism_passed": True, "n_failed": 0}
        return {"reward": .5129, "simulation": result, "experimental": result}

    monkeypatch.setattr(evaluate, "verify", verify)
    feedback.serve(queue, simulation, experiment, ledger, timeout=60, once=True)
    assert calls == list(map(str, range(7)))
    for ticket in requests:
        assert read_json(queue / "responses" / (ticket + ".json")) == {"status": "scored", "reward": .513}
    (experiment / "manifest.json").write_text('{"role":"test"}')
    with pytest.raises(ValueError, match="validation views"):
        feedback.serve(queue, simulation, experiment, ledger, timeout=60, once=True)


@pytest.mark.parametrize("mode", [None, "auto", "combined", "experimental", "simulation"])
def test_harbor_mode_requires_measurements_unless_simulation_requested(tmp_path, mode):
    entry = Path(__file__).resolve().parents[1] / "test.sh"
    python = tmp_path / "python3"
    python.write_text('#!/bin/sh\necho "$@"\n')
    python.chmod(0o755)
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin", "PDE_SURROGATE_VERIFIER_DATA": str(tmp_path)}
    if mode:
        env["PDE_EVALUATION_MODE"] = mode
    result = subprocess.run(["bash", entry], env=env, capture_output=True, text=True)
    if mode != "simulation":
        assert result.returncode == 2 and "manifest.json" in result.stderr
    else:
        assert result.returncode == 0 and "--mode simulation" in result.stdout
    manifest = tmp_path / "experimental/test/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}")
    result = subprocess.run(["bash", entry], env=env, capture_output=True, text=True, check=True)
    expected = "combined" if mode in (None, "auto") else mode
    assert f"--mode {expected} " in result.stdout
