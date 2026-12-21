"""Protect causal long-wave observations and the singleton storage axis."""

from pathlib import Path
import sys

import h5py
import numpy as np
import pytest

ENV = Path(__file__).resolve().parents[1] / "environment"
sys.path.insert(0, str(ENV / "data"))

from files import hash_file, write_json
from experimental import SCHEMA, stage
from ntnu_solitons import DEPTH_M, first_crossing, long_wave_projection


def test_issuance_uses_only_first_incident_context():
    x = np.linspace(0.02, 0.33, 300)
    positions = [0.256, 0.244, 0.232, 0.220, 0.208]
    eta = np.array([0.25 * DEPTH_M * np.exp(-((x - position) / 0.018)**2) for position in positions])
    assert first_crossing(x, eta) == first_crossing(x, eta[:4]) == (3, None)
    eta[4] = np.nan
    assert first_crossing(x, eta) == (3, None)
    eta[:4] *= 1.6
    assert first_crossing(x, eta) == (None, "first incident crest exceeds 0.35 water depths")


def test_projection_preserves_low_modes_and_processes_each_frame_independently():
    pixels = (np.arange(64) + 0.5) / 64
    low = 0.003 + 0.001 * np.cos(2 * np.pi * pixels)
    high = 0.002 * np.cos(5 * np.pi * pixels)
    rows = np.stack([low + high, high])
    np.testing.assert_allclose(long_wave_projection(rows)[0], low, atol=1e-12)
    np.testing.assert_allclose(long_wave_projection(rows)[1], 0, atol=1e-12)
    np.testing.assert_allclose(long_wave_projection(rows[:1])[0], long_wave_projection(rows)[0],
                               atol=1e-15, rtol=0)


def test_scoped_line_keeps_contract_and_has_no_transverse_observation(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    file = source / "wave.h5"
    with h5py.File(file, "x") as h:
        h["fields"] = np.arange(48, dtype=np.float32).reshape(6, 1, 8, 1)
        h["valid"] = np.ones((6, 8, 1), dtype=bool)
        h["x"] = 0.01 * np.arange(8)
        h["y"] = [0.0]
        h["time"] = 0.02 * np.arange(6)

    profile = {"family": "Korteweg–de Vries", "original_dataset": "ape2d/kdv",
               "source": "frozen-source", "version": "1", "observed_spatial_rank": 1,
               "status": "Qualified — Observation-Space Adaptation"}
    row = {
        **profile, "scenario": "wave", "role": "validation", "origin": "physical_measurement",
        "recording": "run-6", "parents": ["run-6"], "acquisition": "measured wave", "condition": "small",
        "file": file.name, "file_sha256": hash_file(file), "guard_frames": 0,
        "channels": ["Surface elevation"], "units": ["m"], "field_scheme": "h",
        "boundaries": ["open", "open", "unobserved", "unobserved"], "constants_json": "{}",
        "variance_floor": 1e-10, "windows": [{"context": [0, 1, 2, 3], "target": [4, 5]}],
    }
    write_json(source / "manifest.json", {"schema": SCHEMA, "role": "validation", "records": [row]})
    registry = {"wave": profile}
    bad = {"wave": {**profile, "observed_spatial_rank": 2}}
    with pytest.raises(ValueError, match="mapping"):
        stage(source, tmp_path / "bad-inputs", tmp_path / "bad-truth", "validation", bad)

    inputs, truth = tmp_path / "inputs", tmp_path / "truth"
    cid = stage(source, inputs, truth, "validation", registry)[0]["case_id"]
    with h5py.File(inputs / "cases" / f"{cid}.h5") as h:
        assert set(h) == {"input", "input_valid", "x", "y", "context_time_s", "lead_time_s"}
        assert h["input"].shape == (4, 1, 8, 1)
        assert h.attrs["observed_spatial_rank"] == 1
        assert h.attrs["domain_extent"][1] == 0
        np.testing.assert_allclose(h["lead_time_s"][()], [0.02, 0.04])
    with h5py.File(truth / "cases" / f"{cid}.h5") as h:
        assert h["target"].shape == (2, 1, 8, 1)
