"""Stage verified physical recordings under the original PDE rollout ABI."""
import hashlib
from pathlib import Path
import secrets

import h5py
import numpy as np

from files import hash_file, read_json, write_json

CONTRACT = "pde-surrogate-rollout/v1"
SCHEMA = "frontier-experimental-forecast/v1"
ROLES = ("validation", "test")
QUALIFIED = {"Qualified — Direct Replacement", "Qualified — Observation-Space Adaptation"}


def manifest(root, role, registered):
    info = read_json(root / "manifest.json")
    if info["schema"] != SCHEMA or info["role"] != role or role not in ROLES or not info["records"]:
        raise ValueError("expected a nonempty experimental role")
    seen, hashes, members = set(), set(), set()
    for row in info["records"]:
        profile = registered.get(row["scenario"], {})
        rank = row.get("observed_spatial_rank", 2)
        if (row["origin"] != "physical_measurement" or profile.get("status") not in QUALIFIED
                or any(row[k] != profile.get(k) for k in ("family", "original_dataset", "source", "version"))
                or rank not in (1, 2) or rank != profile.get("observed_spatial_rank", 2)
                or row["role"] != role or not row["parents"] or not row["acquisition"] or not row["file_sha256"]):
            raise ValueError("unqualified source, incorrect observation mapping or provenance")
        if (seen.intersection(row["parents"]) or len(set(row["parents"])) != len(row["parents"])
                or row["file_sha256"] in hashes or row["file"] in members):
            raise ValueError("acquisition, content or canonical file repeated")
        seen.update(row["parents"])
        hashes.add(row["file_sha256"])
        members.add(row["file"])
    if {r["scenario"] for r in info["records"]} != set(registered):
        raise ValueError("experimental mount lacks a qualified scenario")
    actual = {p.name for p in root.iterdir() if p.is_file() and not p.is_symlink()}
    if actual != {"manifest.json", *members} or any(not p.is_file() or p.is_symlink() for p in root.iterdir()):
        raise ValueError("role mounts contain exactly the registered files")
    return info


def audit_pair(validation, test, registered):
    plans = [manifest(p, r, registered) for p, r in zip((validation, test), ROLES, strict=True)]
    left, right = (plan["records"] for plan in plans)
    for key in ("recording", "file_sha256", "source_record_sha256"):
        if {r[key] for r in left} & {r[key] for r in right}:
            raise ValueError(f"validation/test share {key}")
    if {p for r in left for p in r["parents"]} & {p for r in right for p in r["parents"]}:
        raise ValueError("validation/test share an acquisition parent")
    return hashlib.sha256((hash_file(validation / "manifest.json") +
                           hash_file(test / "manifest.json")).encode()).hexdigest()


def check_windows(windows, size, guard):
    if not windows or not isinstance(guard, int) or guard < 0:
        raise ValueError("missing forecast windows or causal processing support")
    previous = -1
    for window in windows:
        context, target = window["context"], window["target"]
        indices = context + target
        if (len(context) != 4 or not target or any(type(i) is not int for i in indices)
                or sorted(set(indices)) != indices or context[-1] + guard >= target[0]
                or context[0] - guard <= previous or target[-1] + guard >= size):
            raise ValueError("invalid context/target order, overlap or raw processing support")
        previous = target[-1] + guard


def open_record(root, row):
    name = row["file"]
    path = root / name
    if Path(name).name != name or path.is_symlink() or hash_file(path) != row["file_sha256"]:
        raise ValueError("invalid experimental file or checksum")
    file = h5py.File(path, "r")
    try:
        for name in ("fields", "valid", "x", "y", "time"):
            if not isinstance(file.get(name, getlink=True), h5py.HardLink) or file[name].external or file[name].is_virtual:
                raise ValueError("experiment fields require ordinary local datasets")
        t, c, x, y = file["fields"].shape
        if (c != len(row["channels"]) or c != len(row["units"])
                or file["valid"].shape not in ((t, x, y), (t, c, x, y))
                or file["valid"].dtype.kind != "b"):
            raise ValueError("invalid observation geometry or field descriptors")
        for key, size in (("x", x), ("y", y), ("time", t)):
            axis = file[key][()]
            if key == "y" and row.get("observed_spatial_rank", 2) == 1:
                if size != 1 or axis.shape != (1,) or axis[0] != 0:
                    raise ValueError("a line observation requires one transverse storage slot")
                continue
            if (size < 2 or axis.shape != (size,) or not np.isfinite(axis).all() or not (np.diff(axis) > 0).all()
                    or not np.allclose(np.diff(axis), np.diff(axis)[0], rtol=1e-6, atol=1e-12)):
                raise ValueError("axes require finite increasing uniform coordinates")
        check_windows(row["windows"], t, row["guard_frames"])
        return file
    except BaseException:
        file.close()
        raise


def stage(root, inputs, truth, role, registered):
    if inputs.resolve().is_relative_to(truth.resolve()) or truth.resolve().is_relative_to(inputs.resolve()):
        raise ValueError("experimental context and truth roots must be separate")
    verified = manifest(root, role, registered)
    for path in (inputs, truth):
        path.mkdir(mode=0o700, parents=True)
        (path / "cases").mkdir()
    cases, lineage = [], {}
    for row in verified["records"]:
        with open_record(root, row) as file:
            x, y, time = (file[name][()] for name in ("x", "y", "time"))
            extent_y = 0.0 if len(y) == 1 else (y[-1] - y[0]) + (y[1] - y[0])
            for window in row["windows"]:
                cid = secrets.token_hex(12)
                ctx, tgt = window["context"], window["target"]
                f_ctx, f_tgt = file["fields"][ctx], file["fields"][tgt]
                v_ctx, v_tgt = file["valid"][ctx], file["valid"][tgt]
                if (not np.isfinite(f_ctx).all() or not np.isfinite(f_tgt).all()
                        or not v_ctx.reshape(len(ctx), -1).any(axis=1).all()):
                    raise ValueError("invalid trusted context or target")
                with h5py.File(inputs / "cases" / f"{cid}.h5", "x") as inp:
                    inp["input"] = np.where(v_ctx[:, None] if v_ctx.ndim == 3 else v_ctx, f_ctx, 0)
                    inp["input_valid"] = v_ctx
                    inp["x"], inp["y"] = x, y
                    inp["context_time_s"] = time[ctx] - time[ctx[-1]]
                    inp["lead_time_s"] = time[tgt] - time[ctx[-1]]
                    inp.attrs.update({
                        "dataset": row["scenario"], "original_dataset": row["original_dataset"],
                        "pde": row["family"], "fields": row["channels"], "field_units": row["units"],
                        "field_scheme": row["field_scheme"], "dt": float(time[ctx[-1]] - time[ctx[-2]]),
                        "domain_extent": [(x[-1]-x[0])+(x[1]-x[0]), extent_y],
                        "boundary_conditions": row["boundaries"], "constants": row["constants_json"],
                        "axis_order": "TCXY", "n_steps_out": len(tgt),
                    })
                    if len(y) == 1:
                        inp.attrs["observed_spatial_rank"] = 1
                with h5py.File(truth / "cases" / f"{cid}.h5", "x") as out:
                    out["target"], out["target_valid"] = f_tgt, v_tgt
                cases.append({"case_id": cid, "dataset": row["scenario"], "n_steps_out": len(tgt),
                              "original_dataset": row["original_dataset"]})
                lineage[cid] = {"recording": row["recording"], "scenario": row["scenario"],
                                "origin": row["origin"], "family": row["family"], "role": role,
                                "condition": row["condition"], "variance_floor": row["variance_floor"]}
    secrets.SystemRandom().shuffle(cases)
    write_json(inputs / "index.json", {"contract": CONTRACT, "cases": cases})
    write_json(truth / "provenance.json", lineage)
    return cases
