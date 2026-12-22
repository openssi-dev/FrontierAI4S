"""Run the original simulation grader, the measured cohort, or both."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import h5py
import numpy as np

from verifier import isolation, simulation
from experimental import stage as stage_experiments
from files import hash_file, read_json, write_json
from verifier.legacy import load_receipt, package_id
from provenance import TRAINING_LOCK, validate_submission
from score import CONTRACT, EPS, VRMSE_MAX, load_prediction, reward_from_vrmse, score

HERE = Path(__file__).resolve().parent
DATA = HERE if (HERE / "experiments.lock.json").is_file() else HERE.parent / "environment" / "data"
LOCK = DATA / "experiments.lock.json"


def observed_metrics(prediction, target, mask):
    valid = np.broadcast_to(mask[:, None] if mask.ndim == 3 else mask, target.shape)
    counts = valid.sum(axis=(2, 3))
    if (counts < 2).any():
        raise ValueError("spatial variance requires two supported observations")
    values = np.where(valid, target, 0)
    mean = values.sum(axis=(2, 3)) / counts
    variance = np.where(valid, (target - mean[:, :, None, None]) ** 2, 0).sum(axis=(2, 3)) / (counts - 1)
    error = np.where(valid, (prediction - target) ** 2, 0)
    per = np.minimum(np.sqrt((error.sum(axis=(2, 3)) / counts) / (variance + EPS)), VRMSE_MAX)
    total = counts.sum(axis=1)
    joint = np.minimum(np.sqrt((error.sum(axis=(1, 2, 3)) / total) /
                               ((values ** 2).sum(axis=(1, 2, 3)) / total + EPS)), VRMSE_MAX)
    return per, joint


def experiment_cases(source, inputs, truth, role):
    lock = read_json(LOCK)
    pinned = lock["roles"][role]
    if hash_file(source / "manifest.json") != pinned["experiment_sha256"]:
        raise ValueError(f"incorrect experimental role manifest for {role}")
    stage_experiments(source, inputs, truth, role, lock["experimental"])
    index = read_json(inputs / "index.json")
    lineage = read_json(truth / "provenance.json")
    by_id = {case["case_id"]: case for case in index["cases"]}
    # Use the manifest order for stable scoring and opaque, separate case identifiers for inference.
    rows = []
    for cid, record in lineage.items():
        row = by_id[cid]
        row["observation_scenario"] = row["dataset"]
        row["dataset"] = "experimental/" + row["original_dataset"]
        with h5py.File(inputs / "cases" / f"{cid}.h5", "r+") as ctx, \
                h5py.File(truth / "cases" / f"{cid}.h5", "r+") as target:
            ctx.attrs["dataset"] = row["dataset"]
            ctx.attrs["observation_scenario"] = row["observation_scenario"]
            target.attrs["fields"] = ctx.attrs["fields"]
        rows.append(row)
    index["cases"] = rows
    write_json(inputs / "index.json", index)
    return lineage


def copy_inputs(source, dest, rows):
    (dest / "cases").mkdir(parents=True, mode=0o700)
    for row in rows:
        filename = row["case_id"] + ".h5"
        shutil.copyfile(source / "cases" / filename, dest / "cases" / filename)
    write_json(dest / "index.json", {"contract": CONTRACT, "cases": rows})


def verified_mode(*protected):
    mode = isolation.select_mode()
    if (mode == "subprocess" or
            ((mode != "bwrap" or isolation.unshare_flags() != isolation.UNSHARE_ALL)
             and set(os.listdir("/sys/class/net")) != {"lo"})):
        raise RuntimeError("evaluation requires an offline Linux isolation boundary")
    if mode == "uid":
        visible = [path.name for path in protected if isolation.runner_can_reach(path)]
        if visible:
            raise RuntimeError(f"operator data is visible to the inference UID: {visible}")
    return mode


def evaluate_staged(sealed, inputs, truth, source, work, timeout, *, lineage=None):
    experimental = lineage is not None
    rows = read_json(inputs / "index.json")["cases"]
    groups = defaultdict(list)
    for row in rows:
        key = (lineage[row["case_id"]]["scenario"], lineage[row["case_id"]]["recording"]) if experimental else row["case_id"]
        groups[key].append(row)
    batches = [[r[i] for r in groups.values() if i < len(r)] for i in range(max(map(len, groups.values())))]
    predictions = work / "predictions"
    predictions.mkdir(parents=True, mode=0o700)
    (predictions / "cases").mkdir()
    mode = verified_mode(source, truth, inputs, predictions)
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "PIP_NO_INDEX": "1",
           "PYTHONDONTWRITEBYTECODE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    # Forward only runtime settings, never the operator's other environment.
    env = {k: env[k] for k in ("PATH", "OMP_NUM_THREADS", "HF_HUB_OFFLINE", "PIP_NO_INDEX",
                              "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "LD_LIBRARY_PATH",
                              "PYTHONDONTWRITEBYTECODE", "CUBLAS_WORKSPACE_CONFIG") if k in env}
    deadline = time.monotonic() + timeout

    def run(batch, name, log):
        inp, output = work / f"input-{name}", work / f"output-{name}"
        copy_inputs(inputs, inp, batch)
        output.mkdir(mode=0o700)
        rc, _, _ = simulation.run_call(sealed, inp, output, work, env, max(0.01, deadline - time.monotonic()),
                                       log, mode, name)
        inp.chmod(0o700)
        return rc, output

    statuses = []
    with simulation._private_log(work / "inference.log") as log:
        for i, batch in enumerate(batches):
            if time.monotonic() >= deadline:
                break
            rc, output = run(batch, str(i), log)
            statuses.append(rc)
            member = output / "cases"
            if member.is_dir() and not member.is_symlink():
                for row in batch:
                    name = row["case_id"] + ".h5"
                    if os.path.lexists(member / name):
                        (member / name).rename(predictions / "cases" / name)
    options = dict(observed_metrics=observed_metrics, group_for_dataset=lambda _: "experimental") if experimental else {}
    report = score(inputs, truth, predictions, **options)
    replay = False
    if len(statuses) == len(batches) and all(rc == 0 for rc in statuses) and not report["n_failed"] and time.monotonic() < deadline:
        subset = {}
        for row in batches[0]:
            subset.setdefault(row["dataset"], row)
        chosen = list(reversed(tuple(subset.values()))) if experimental else batches[0][:3][::-1]
        with simulation._private_log(work / "determinism.log") as log:
            rc, output = run(chosen, "repeat", log)
        replay = rc == 0
        for row in chosen:
            name = row["case_id"] + ".h5"
            with h5py.File(truth / "cases" / name, "r") as target:
                shape = target["target"].shape
            a, _ = load_prediction(predictions / "cases" / name, shape)
            b, _ = load_prediction(output / "cases" / name, shape)
            replay &= b is not None and np.array_equal(a, b)
    report.update(isolation=mode, determinism_passed=bool(replay), inference_exit_codes=statuses)
    return report


def published(simulation_report, experiment_report):
    sim = None if simulation_report is None else simulation_report["reward"]
    exp = None if experiment_report is None else experiment_report["reward"]
    reward = 0.8 * sim + 0.2 * exp if sim is not None and exp is not None else (sim if exp is None else exp)
    per_pde = {}
    for label, report in (("simulation", simulation_report), ("experimental", experiment_report)):
        if report is None:
            continue
        families = defaultdict(list)
        for dataset, stats in report["datasets"].items():
            family = "ape2d/gray-scott" if dataset.startswith("ape2d/gs_") else dataset
            families[family].append(stats)
        per_pde[label] = {name: {"windows": sum(v["n_cases"] for v in values),
                                 "reward": reward_from_vrmse(float(np.mean([v["vrmse"] for v in values])))}
                          for name, values in families.items()}
    return {"score": reward, "reward": reward, "simulation_score": sim, "experimental_score": exp,
            "per_pde": per_pde, "simulation": simulation_report, "experimental": experiment_report}


def refuse_package(output, reason):
    report = {"score": 0.0, "reward": 0.0, "rule_violation": reason}
    simulation.refuse(output, {}, reason)
    write_json(output / "report.json", report)
    return report


def verify(args):
    if args.reuse_simulation and (args.mode != "combined" or not args.legacy_receipt):
        raise ValueError("historical simulation reuse requires combined mode and an operator receipt")
    if args.mode != "simulation" and args.split not in ("test", "validation"):
        raise ValueError("experimental evaluation supports validation and test")
    if args.legacy_receipt and (args.split != "test" or not args.receipt_sha256 or not args.archived_report):
        raise ValueError("legacy runs require a pinned receipt and report for canonical test")
    if args.split == "validation" and args.mode != "experimental" and not args.staged_simulation:
        raise ValueError("validation requires operator-staged simulation windows")
    if args.staged_simulation and args.split not in ("validation", "test"):
        raise ValueError("staged simulation supports validation and test")
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="pde-eval-") as tmp:
        root = Path(tmp)
        root.chmod(0o711)
        sealed = root / "submission"
        error = simulation.seal_package(args.submission, sealed)
        if error:
            return refuse_package(args.output, error)
        archival = None
        if args.legacy_receipt:
            archival = load_receipt(sealed, args.submission, args.manifest,
                                    read_json(TRAINING_LOCK)["upstream_split_sha256"], args.legacy_receipt,
                                    args.receipt_sha256, args.archived_report)
        else:
            try:
                validate_submission(sealed)
            except (OSError, ValueError) as exc:
                return refuse_package(args.output, f"invalid submission provenance: {exc}")
        sim = exp = None
        deadline = time.monotonic() + args.timeout
        if args.mode != "experimental":
            if args.reuse_simulation:
                sim = {**archival, "archived": True}
            elif args.staged_simulation:
                source = args.staged_simulation
                index = source / "input" / "index.json"
                pinned = read_json(LOCK)[f"simulation_{args.split}_index_sha256"]
                if hash_file(index) != pinned:
                    raise ValueError("staged simulation index does not match the pinned cases")
                sim = evaluate_staged(sealed, source / "input", source / "truth", source, root / "simulation", args.timeout)
            else:
                if args.mode == "combined" and hash_file(args.manifest) != read_json(TRAINING_LOCK)["upstream_split_sha256"]:
                    raise ValueError("combined test requires the complete simulation split")
                verified_mode(args.simulation_data)
                simulation_output = args.output if args.mode == "simulation" else args.output / "simulation"
                subprocess.run([sys.executable, str(HERE / "verifier/simulation.py"), "--submission", str(sealed),
                                "--data", str(args.simulation_data), "--manifest", str(args.manifest),
                                "--split", args.split, "--output", str(simulation_output),
                                "--work", str(root / "simulation"), "--timeout", str(args.timeout)], check=True)
                sim = read_json(simulation_output / "report.json")
        if args.mode != "simulation":
            inputs, truth = root / "experiment-input", root / "experiment-truth"
            lineage = experiment_cases(args.experiment, inputs, truth, args.split)
            remaining = max(0.0, deadline - time.monotonic())
            exp = evaluate_staged(sealed, inputs, truth, args.experiment, root / "experiment", remaining, lineage=lineage)
            for name in ("inference.log", "determinism.log"):
                path = root / "experiment" / name
                if path.is_file():
                    shutil.copyfile(path, args.output / ("experimental-" + name))
        report = {**(sim if exp is None else {}), **published(sim, exp),
                  "submission_sha256": package_id(sealed), "role": args.split}
        write_json(args.output / "report.json", report)
        write_json(args.output / "reward.json", {key: report[key] for key in ("score", "reward")})
        (args.output / "reward.txt").write_text(f"{report['reward']}\n")
        return report


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=("simulation", "experimental", "combined"), required=True)
    cli.add_argument("--split", choices=("validation", "test", "test_long"), default="test")
    for arg in ("submission", "simulation-data", "staged-simulation", "experiment", "output", "scratch",
                "legacy-receipt", "archived-report"):
        cli.add_argument("--" + arg, type=Path, required=arg in ("submission", "output"))
    cli.add_argument("--manifest", type=Path, default=DATA / "split.json")
    cli.add_argument("--receipt-sha256")
    cli.add_argument("--reuse-simulation", action="store_true")
    cli.add_argument("--timeout", type=float, default=14400)
    return cli


if __name__ == "__main__":
    ap = parser()
    options = ap.parse_args()
    if options.mode != "simulation" and options.experiment is None:
        ap.error("experimental evaluation requires --experiment")
    if (options.mode != "experimental" and not options.reuse_simulation
            and options.simulation_data is None and options.staged_simulation is None):
        ap.error("simulation evaluation requires --simulation-data")
    verify(options)
