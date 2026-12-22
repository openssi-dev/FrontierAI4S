"""Check the physical observation operator and preserve distinct frozen cohorts."""

from pathlib import Path
import sys

import numpy as np
import pytest

ENV = Path(__file__).resolve().parents[2] / "environment"
sys.path.insert(0, str(ENV / "data"))

from schatz_kolmogorov import CORE_X, CORE_Y, PITCH_M, SOURCE_SHAPE, core_vorticity


def test_curl_uses_calibrated_axes_and_only_current_frame():
    x, y = np.indices(SOURCE_SHAPE[1:]) * PITCH_M
    u = np.stack([1 + 2 * y, 5 + 10 * y])
    v = np.stack([1 + 5 * x, 5 + 4 * x])
    curl = core_vorticity(u, v, PITCH_M)
    assert curl.shape == (2, 52, 52)
    np.testing.assert_allclose(curl[0], 3)
    np.testing.assert_allclose(curl[1], -6)
    np.testing.assert_array_equal(core_vorticity(u[:1], v[:1], PITCH_M)[0], curl[0])

    u[:, CORE_X.start - 1, CORE_Y.start] = 0
    v[:, CORE_X.start - 1, CORE_Y.start] = 0
    with pytest.raises(ValueError, match="support"):
        core_vorticity(u, v, PITCH_M)
