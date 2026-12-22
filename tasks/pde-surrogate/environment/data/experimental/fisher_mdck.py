"""Materialize the released MDCK density measurements using fixed assay-level roles."""
import hashlib
import io
import json

import h5py
import numpy as np

from files import hash_file

SCENARIO = "fisher-mdck"
ASSAYS = {"validation": (1, 3, 5, 7), "test": (2, 4, 6, 8)}
WINDOW_STARTS = (0, 34)
CONTEXT = 4
HORIZON = 26
FRAME_INTERVAL_S = 20 * 60
GRID_INTERVAL_M = 29.2e-6


def prepare_records(bundle, destination, profile, role):
    source_hash = profile["archive_sha256"]
    windows = [{
        "context": list(range(start, start+CONTEXT)),
        "target": list(range(start+CONTEXT, start+CONTEXT+HORIZON)),
    } for start in WINDOW_STARTS]
    rows = []
    for run in ASSAYS[role]:
        identity = f"zenodo-10594283-xy{run}"
        file = destination / (identity + ".h5")
        fingerprint = hashlib.sha256()
        frames = []
        for frame in range(1, 78):
            original = bundle.read(f"csv_data/xy{run}/t{frame:03}.csv")
            fingerprint.update(original)
            image = np.loadtxt(io.BytesIO(original), delimiter=",", dtype=np.float32)
            if image.shape != (150, 150) or not np.isfinite(image).all() or (image < 0).any():
                raise ValueError(f"unusable density frame {run}/{frame}")
            # Archive documentation defines array indices in x,y order.
            frames.append(image)
        data = np.stack(frames)[:, None]
        axis = (np.arange(150, dtype=np.float64)+0.5)*GRID_INTERVAL_M
        with h5py.File(file, "x") as h:
            h.create_dataset("fields", data=data, compression="lzf", chunks=(1, 1, 150, 150))
            h.create_dataset("valid", data=np.ones((len(data), 150, 150), dtype=bool),
                             compression="lzf")
            h["x"], h["y"] = axis, axis
            h["time"] = np.arange(len(data), dtype=np.float64)*FRAME_INTERVAL_S
        rows.append({
            "scenario": SCENARIO, **{k: profile[k] for k in ("family", "original_dataset", "source", "version", "license")},
            "role": role, "recording": identity, "parents": [identity],
            "origin": "physical_measurement",
            "acquisition": "Individually documented MDCK barrier assay, 4× phase microscopy and framewise nuclei-density boxes.",
            "condition": f"barrier-assay-xy{run}", "file": file.name, "file_sha256": hash_file(file),
            "source_record_sha256": fingerprint.hexdigest(), "source_file_sha256": source_hash,
            "channels": ["Concentration"], "units": ["cells/mm^2"], "field_scheme": "c",
            "boundaries": ["open"]*4, "constants_json": json.dumps({"density_aperture_um": 58.4}),
            "variance_floor": 1e-7, "guard_frames": 0, "windows": windows,
            "grid": {"shape_xy": [150, 150], "first_center_m": [float(axis[0])]*2,
                     "spacing_m": [GRID_INTERVAL_M]*2},
            "time": {"frames": len(data), "offset_s": 0, "cadence_s": FRAME_INTERVAL_S,
                     "reference": "relative to the first released frame"},
            "measurement_mask": "all finite released density cells; zero density is a measurement",
        })
    return rows
