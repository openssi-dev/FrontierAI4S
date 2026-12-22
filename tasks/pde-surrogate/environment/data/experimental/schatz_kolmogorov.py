"""Prepare Kolmogorov-flow vorticity from measured interface velocities."""

import json

import h5py
import numpy as np


from files import hash_file


SCENARIO = "kolmogorov-schatz-piv"
SOURCE_SHAPE = (598, 95, 127)
PITCH_M = float(np.float32(0.0019218826200813055))
CADENCE_S = 1.0
CORE_X = slice(21, 73)
CORE_Y = slice(39, 91)
STARTS = (12, 162, 312, 462)
HORIZON = 26


def core_vorticity(u, v, pitch):
    """The released HDF5 axes are time, x, y, as checked against dx/dy arrays."""
    if (u.shape != v.shape or u.ndim != 3 or u.shape[1:] != SOURCE_SHAPE[1:]
            or not np.isfinite(u).all() or not np.isfinite(v).all()):
        raise ValueError("invalid PIV snapshot geometry or velocity samples")
    x, y = CORE_X, CORE_Y
    vx = v[:, x.start + 1:x.stop + 1, y] - v[:, x.start - 1:x.stop - 1, y]
    uy = u[:, x, y.start + 1:y.stop + 1] - u[:, x, y.start - 1:y.stop - 1]
    # Zero-filled cells outside the measured rectangle must never enter the stencil.
    support = (u != 0) | (v != 0)
    if not (support[:, x.start - 1:x.stop + 1, y.start - 1:y.stop + 1]).all():
        raise ValueError("PIV spatial support is incomplete inside the registered bulk crop")
    return ((vx - uy) / (2 * pitch)).astype(np.float32)


def prepare_record(raw, destination, profile, role):
    source = profile["runs"][role]
    path = raw / source["name"]
    if hash_file(path) != source["sha256"]:
        raise ValueError(f"Bad PIV source checksum for {source['name']}")
    with h5py.File(path) as file:
        if (tuple(float(file[key][0, 0]) for key in ("dx", "dy", "dt")) != (PITCH_M, PITCH_M, CADENCE_S)
                or any(file[key].shape != SOURCE_SHAPE for key in ("U_t", "V_t"))):
            raise ValueError("PIV clock or grid differs from its registered calibration")
        vorticity = core_vorticity(file["U_t"][()], file["V_t"][()], PITCH_M)
    identity = f"osf-tez6c-re{source['re']:.2f}"
    output = destination / f"{identity}.h5"
    count, nx, ny = vorticity.shape
    x, y = [(np.arange(n, dtype=np.float64) - (n - 1) / 2) * PITCH_M for n in (nx, ny)]
    with h5py.File(output, "x") as file:
        file.create_dataset("fields", data=vorticity[:, None], compression="lzf", chunks=(1, 1, nx, ny))
        file.create_dataset("valid", data=np.ones((count, nx, ny), dtype=bool), compression="lzf")
        file["x"], file["y"], file["time"] = x, y, CADENCE_S * np.arange(count, dtype=np.float64)
    return {
        "scenario": SCENARIO, **{k: profile[k] for k in ("family", "original_dataset", "source", "version", "license")},
        "role": role, "recording": identity, "parents": [identity], "origin": "physical_measurement",
        "acquisition": "Separate steady-current two-layer tank run. Fluorescent PIV at the electrolyte–dielectric interface.",
        "condition": f"weakly turbulent, nominal Reynolds number {source['re']:.2f}",
        "file": output.name, "file_sha256": hash_file(output),
        "source_record_sha256": source["sha256"], "source_file_sha256": source["sha256"],
        "channels": ["Vorticity"], "units": ["s^-1"], "field_scheme": "v", "boundaries": ["open"] * 4,
        "constants_json": json.dumps({"Reynolds number": source["re"], "magnet width (m)": 0.0127,
                                       "reference viscosity (m^2/s)": 3.26e-6}),
        "grid": {"shape_xy": [nx, ny], "first_center_m": [float(x[0]), float(y[0])],
                 "spacing_m": [PITCH_M, PITCH_M], "raw_crop_xy": [[CORE_X.start, CORE_X.stop], [CORE_Y.start, CORE_Y.stop]]},
        "time": {"frames": count, "cadence_s": CADENCE_S, "offset_s": 0,
                 "reference": "relative to first released field; absolute acquisition clock unavailable"},
        "measurement_mask": "Full central stencil support. Zero-filled exterior and near-wall cells are outside the crop.",
        "observation": "Per-frame centered spatial curl of measured interface velocities in m/s, retaining native grid and cadence.",
        "variance_floor": 1e-7, "guard_frames": 1,
        "windows": [{"context": list(range(start, start + 4)),
                     "target": list(range(start + 6, start + 6 + HORIZON))} for start in STARTS],
    }
