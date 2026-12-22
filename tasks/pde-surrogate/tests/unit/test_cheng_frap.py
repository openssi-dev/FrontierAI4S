"""Checks for the planar TIRF observation operator and frozen acquisition provenance."""

from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("PIL")
DATA = Path(__file__).resolve().parents[2] / "environment" / "data"
sys.path.insert(0, str(DATA))
from cheng_frap import CONTEXT, SCENARIO, observe, prepare_record
from files import read_json


def synthetic_camera_exposures():
    yy, xx = np.indices((256, 256))
    baseline = np.full((256, 256), 200., dtype=np.float64)
    spot = np.exp(-((xx - 151)**2 + (yy - 107)**2) / 17.)
    image = baseline - 60 * spot
    frames = np.stack([image * factor for factor in np.linspace(1, 0.8, 10)])
    return baseline, frames


def test_frap_uses_only_prebleach_and_same_frame_gain_for_context():
    baseline, frames = synthetic_camera_exposures()
    forecast_fields, support, receipt = observe(baseline, frames, 0.5)
    assert receipt["center_binned_yx"] == [107, 151]
    assert forecast_fields.shape == (10, 64, 64)
    assert support.dtype == np.bool_
    assert support[32, 32] and not support[0, 0]
    np.testing.assert_allclose(forecast_fields[0], forecast_fields[-1], atol=1e-7)

    future_changed = frames.copy()
    future_changed[CONTEXT:, 103:115, 148:157] *= 0.6
    changed, changed_support, _ = observe(baseline, future_changed, 0.5)
    np.testing.assert_array_equal(support, changed_support)
    np.testing.assert_array_equal(forecast_fields[:CONTEXT], changed[:CONTEXT])
    assert not np.array_equal(forecast_fields[CONTEXT:], changed[CONTEXT:])


def test_frap_rejects_changed_acquisition_bytes(tmp_path):
    profile = read_json(DATA / "experiments.lock.json")["experimental"][SCENARIO]
    for kind in ("before", "after"):
        (tmp_path / f"B4_{kind}.tif").write_bytes(b"substitute frame")
    with pytest.raises(ValueError, match="source checksums differ"):
        prepare_record(tmp_path, tmp_path, profile, "validation")
