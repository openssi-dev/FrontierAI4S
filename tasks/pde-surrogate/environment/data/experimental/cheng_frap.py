"""Build the frozen planar lipid-diffusion cohort from measured TIRF movies."""

import hashlib
import json

import h5py
import numpy as np
from PIL import Image

from files import hash_file


SCENARIO = "diffusion-frap"
BIN = 8
CROP = 64
CONTEXT = 4
HORIZON = 6
PHYSICAL_RADIUS_UM = 5.0
OBSERVATION_SIGMA_UM = 1.3


def read_stack(path, expected_frames, take):
    with Image.open(path) as image:
        desc = str(image.tag_v2[270]).split("\0", 1)[0]
        attrs = dict(line.split("=", 1) for line in desc.splitlines() if "=" in line)
        if attrs.get("unit") != "micron" or image.size != (2048, 2048) or image.n_frames != expected_frames:
            raise ValueError(f"Unexpected TIRF geometry or frame count in {path.name}")
        pitch = tuple(1 / float(image.tag_v2[tag]) for tag in (282, 283))
        if not all(np.isfinite(p) and p > 0 for p in pitch) or abs(pitch[0] - pitch[1]) > 1e-6:
            raise ValueError(f"Invalid camera pixel size in {path.name}")
        raster = []
        for frame in range(take):
            image.seek(frame)
            values = np.asarray(image)
            if values.dtype.kind != "u" or values.dtype.itemsize != 2:
                raise ValueError(f"Expected 16-bit camera photon counts in {path.name}")
            raster.append(values.reshape(2048 // BIN, BIN, 2048 // BIN, BIN).mean(axis=(1, 3)))
    return np.stack(raster), pitch[0], attrs


def spatial_filter(values, pitch, sigma):
    ky = np.fft.fftfreq(values.shape[-2], pitch)
    kx = np.fft.rfftfreq(values.shape[-1], pitch)
    gaussian = np.exp(-2 * np.pi**2 * sigma**2 * (ky[:, None]**2 + kx[None, :]**2))
    return np.fft.irfft2(np.fft.rfft2(values, axes=(-2, -1)) * gaussian, axes=(-2, -1))


def observe(before, after, pitch):
    """Use the prebleach exposure, first context image, and same-frame gain controls."""
    if not np.isfinite(before).all() or np.any(before <= 0) or not np.isfinite(after).all():
        raise ValueError("Nonfinite or nonpositive prebleach camera reference")
    first_ratio = np.median(after[0] / before)
    first_loss = spatial_filter(before * first_ratio - after[0], pitch, 1.2)
    half = CROP // 2
    interior = first_loss[half:-half, half:-half]
    y, x = np.array(np.unravel_index(np.argmax(interior), interior.shape)) + half
    sy, sx = slice(y-half, y+half), slice(x-half, x+half)
    yy, xx = np.indices(before.shape)
    radius = np.hypot(yy-y, xx-x) * pitch
    annulus = (radius >= 18) & (radius <= 26)
    gain = np.median(after[:, annulus] / before[annulus], axis=1)
    if not np.isfinite(gain).all() or np.any(gain <= 0):
        raise ValueError("Unmeasurable same-frame annular gain")
    reference = before[sy, sx]
    deficit = (reference - after[:, sy, sx] / gain[:, None, None]) / np.median(reference)
    smoothed = spatial_filter(deficit, pitch, OBSERVATION_SIGMA_UM)
    core = radius[sy, sx] <= PHYSICAL_RADIUS_UM
    metadata = {
        "center_binned_yx": [int(y), int(x)],
        "gain_bounds": [float(gain.min()), float(gain.max())],
        "valid_spatial_cells": int(core.sum()),
    }
    # Camera rasters are y,x. The forecast ABI stores x,y with each axis increasing.
    return smoothed.transpose(0, 2, 1).astype(np.float32), core.T, metadata


def prepare_record(raw, destination, profile, role):
    selected = profile["source_pairs"][role]
    well = selected["well"]
    actual = {kind: hash_file(raw / f"{well}_{kind}.tif") for kind in ("before", "after")}
    if actual != selected["sha256"]:
        raise ValueError(f"TIRF source checksums differ for plate 2 well {well}")
    ref, capture_pitch, _ = read_stack(raw / f"{well}_before.tif", 1, 1)
    count = CONTEXT + HORIZON
    post, after_pitch, attrs = read_stack(raw / f"{well}_after.tif", 20, count)
    interval = float(attrs["finterval"])
    if capture_pitch != after_pitch or not np.isfinite(interval) or interval <= 0:
        raise ValueError(f"Inconsistent TIRF coordinate or frame calibration in well {well}")
    pitch = capture_pitch * BIN
    fields, valid, observation = observe(ref[0], post, pitch)
    axis = (np.arange(CROP, dtype=np.float64) - CROP // 2) * pitch * 1e-6
    identity = f"zenodo-7963395-plate2-{well}"
    path = destination / f"{identity}.h5"
    with h5py.File(path, "x") as h:
        h.create_dataset("fields", data=fields[:, None], compression="lzf", chunks=(1, 1, CROP, CROP))
        h.create_dataset("valid", data=np.broadcast_to(valid, (count, CROP, CROP)), compression="lzf")
        h["x"], h["y"], h["time"] = axis, axis, np.arange(count, dtype=np.float64) * interval
    key = hashlib.sha256((actual["before"] + actual["after"]).encode()).hexdigest()
    return {
        "scenario": SCENARIO, **{k: profile[k] for k in ("family", "original_dataset", "source", "version", "license")},
        "role": role, "recording": identity, "parents": [identity], "origin": "physical_measurement",
        "acquisition": f"Isolated supported bilayer in plate 2 well {well}; TIRF images after a 5 µm spot bleach.",
        "condition": f"{selected['peg_percent']} percent PEG5000-PE",
        "file": path.name, "file_sha256": hash_file(path),
        "source_record_sha256": key, "source_file_sha256": actual["after"], "source_file_sha256_by_exposure": actual,
        "channels": ["Density"], "units": ["relative fluorescence deficit"], "field_scheme": "d",
        "boundaries": ["open"] * 4,
        "constants_json": json.dumps({"bleach_diameter_um": 5, "PEG5000_PE_percent": selected["peg_percent"]}),
        "variance_floor": 1e-7, "guard_frames": 0,
        "windows": [{"context": list(range(CONTEXT)), "target": list(range(CONTEXT, count))}],
        "grid": {"shape_xy": [CROP, CROP], "first_center_m": [float(axis[0])] * 2,
                 "spacing_m": [pitch * 1e-6] * 2, "native_camera_pixel_um": capture_pitch},
        "time": {"frames": count, "source_frames": 20, "offset_s": 0, "cadence_s": interval,
                 "reference": "relative to the first post-bleach exposure"},
        "measurement_mask": "fixed crop cells within 5 µm of the center located in the first context image",
        "observation": {"gaussian_sigma_um": OBSERVATION_SIGMA_UM, "binning_pixels": BIN,
                        "annular_gain_control_um": [18, 26], **observation},
    }
