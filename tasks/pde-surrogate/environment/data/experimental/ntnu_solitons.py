"""Materialize the shallow-water soliton observation from its public archives."""
import hashlib
from io import BytesIO
import json
from pathlib import Path

import h5py
import numpy as np


from files import hash_file

SCENARIO = "kdv-ntnu-solitary-wave"
DEPTH_M = 0.032
GRAVITY = 9.81
DT_S = 0.02
SPACING_M = 0.00029296875
SOURCE_X = 1200
CORE = slice(64, -64)
HORIZON = 10
MODES = 3
MEMBER_PREFIX = {"validation": ("train", 18), "test": ("test", 7)}


def first_crossing(x, elevation):
    """Issue once on the first resolvable incident crest, using only past frames."""
    for issue in range(3, len(elevation)):
        context = elevation[issue - 3:issue + 1]
        if not np.isfinite(context).all() or (context < 0).any() or (context > 0.8 * DEPTH_M).any():
            continue
        cells = context.argmax(axis=1)
        positions = x[cells]
        peak = context[np.arange(4), cells] / DEPTH_M
        if (0.205 < positions[-1] < 0.235 and 0.024 < positions[0] - positions[-1] < 0.055
                and (np.diff(positions) <= 0.002).all() and peak.min() >= 0.16):
            if peak.max() > 0.35:
                return None, "first incident crest exceeds 0.35 water depths"
            return issue, None
    return None, "no observed incident crest met the context rule"


def long_wave_projection(elevation):
    """Keep the constant and three longest aperture modes independently at each time."""
    size = elevation.shape[-1]
    positions = np.arange(size, dtype=np.float64) + 0.5
    waves = np.cos(np.pi * np.arange(1, MODES + 1)[:, None] * positions / size)
    weights = (2 / size) * (elevation @ waves.T)
    return elevation.mean(axis=-1, keepdims=True) + weights @ waves


def read_mat(member, key):
    # SciPy is used for operator preparation only.
    from scipy.io import loadmat

    values = loadmat(BytesIO(member), variable_names=(key,))[key]
    if values.dtype.kind != "f":
        raise ValueError(f"expected a floating-point optical measurement in {key}")
    return values.astype(np.float64, copy=False)


def read_axis(archive):
    source_x = read_mat(archive.read("Processed_mat/x_coordinates.mat"), "x_coordinates")
    if (source_x.shape != (1, SOURCE_X)
            or not np.allclose(source_x[0], SPACING_M * np.arange(SOURCE_X), atol=1e-10, rtol=0)):
        raise ValueError("unexpected calibrated profile grid")
    return source_x[0, CORE]


def prepare_record(archive, member_name, x, destination, profile, role):
    member = archive.read(member_name)
    eta = read_mat(member, "y_coordinates")
    if eta.ndim != 2 or eta.shape[1] != SOURCE_X or len(eta) < 4 + HORIZON:
        raise ValueError(f"bad optical profile structure in {member_name}")
    eta = eta[:, CORE]
    issue, reason = first_crossing(x, eta)
    if issue is None:
        return None, reason
    end = issue + HORIZON + 1
    if end > len(eta):
        raise ValueError(f"incomplete forecast after issuance in {member_name}")
    index = issue - 3
    observed = eta[index:end]
    # A missing edge cannot enter a nonlocal optical projection. Apply the same
    # independent quality rule to each frame before projecting a complete aperture.
    valid_frame = (np.isfinite(observed) & (observed >= 0) & (observed <= 0.8 * DEPTH_M)).all(axis=1)
    if not valid_frame.all():
        raise ValueError(f"incomplete optical support after issuance in {member_name}")
    projected = long_wave_projection(observed)
    context = observed[:4]
    retained = (1 - np.sum((projected[:4] - context)**2)
                / np.sum((context - context.mean(axis=1, keepdims=True))**2))
    identity = f"ntnu-mrtnpi-{Path(member_name).stem.replace('_', '-')}"
    output = destination / f"{identity}.h5"
    with h5py.File(output, "x") as file:
        file.create_dataset("fields", data=projected[:, None, :, None].astype(np.float32), compression="lzf")
        file["valid"] = np.broadcast_to(valid_frame[:, None, None], (len(projected), len(x), 1))
        file["x"], file["y"] = x, np.array([0.0], dtype=np.float64)
        file["time"] = DT_S * np.arange(len(projected), dtype=np.float64)

    return {
        "scenario": SCENARIO,
        **{key: profile[key] for key in ("family", "original_dataset", "source", "version", "license")},
        "role": role, "recording": identity, "parents": [identity], "origin": "physical_measurement",
        "acquisition": "Individually filmed gravity soliton following a separate manual piston release.",
        "condition": "First incident elevation crest with 0.16–0.35 relative amplitude in observed context.",
        "file": output.name, "file_sha256": hash_file(output),
        "source_record_sha256": hashlib.sha256(member).hexdigest(), "source_file_sha256": profile["archive_sha256"],
        "source_member": member_name, "source_context_indices": list(range(index, issue + 1)),
        "source_target_indices": list(range(issue + 1, end)),
        "context_long_wave_variance_fraction": round(float(retained), 8),
        "channels": ["Low-wavenumber surface elevation"], "units": ["m"], "field_scheme": "h",
        "observed_spatial_rank": 1, "boundaries": ["open", "open", "unobserved", "unobserved"],
        "constants_json": json.dumps({"water_depth_m": DEPTH_M, "gravity_m_s2": GRAVITY,
                                      "wave_propagation_x_sign": -1, "nonzero_aperture_modes": MODES}),
        "grid": {"shape_xy": [len(x), 1], "first_center_m": [float(x[0]), None],
                 "spacing_m": [SPACING_M, None], "transverse_axis": "singleton unobserved storage slot"},
        "time": {"frames": len(projected), "cadence_s": DT_S, "offset_s": 0,
                 "reference": "relative to first selected camera frame; methods specify 50 fps"},
        "measurement_mask": "Complete optical edge support on trimmed interior required in every scored frame.",
        "observation": "Causal, frame-local cosine projection of published spatially smoothed LIF surface height.",
        "variance_floor": 1e-10, "guard_frames": 0,
        "windows": [{"context": list(range(4)), "target": list(range(4, 4 + HORIZON))}],
    }, None

def prepare_records(archive, destination, profile, role):
    x = read_axis(archive)
    prefix, count = MEMBER_PREFIX[role]
    records = []
    for number in range(1, count + 1):
        member = f"Processed_mat/{prefix}_{number}.mat"
        row, _ = prepare_record(archive, member, x, destination, profile, role)
        if row is not None:
            records.append(row)
    if not records:
        raise ValueError(f"no qualifying optical profiles for {role}")
    return records
