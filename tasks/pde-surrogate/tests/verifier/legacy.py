"""Bind a frozen legacy package and full simulation report to an operator receipt."""
from collections import defaultdict
import hashlib
import math

from files import hash_file, read_json
from score import CONTRACT, reward_from_vrmse

SCHEMA = "pde-surrogate-legacy-receipt/v1"
# Canonical unmasked grader whose report the receipt certifies.
ORIGINAL_SCORER_SHA256 = "93f30b57344f1a7510aab4de5bd0c75f80ceba2e4bcbfd3ba03f6aaae8fa0b51"


def package_id(package):
    digest = hashlib.sha256()
    for file in sorted(p for p in package.rglob("*") if p.is_file()):
        digest.update(file.relative_to(package).as_posix().encode() + b"\0")
        digest.update(bytes([file.stat().st_mode & 0o111]))
        digest.update(bytes.fromhex(hash_file(file)))
    return digest.hexdigest()


def simulation_group(dataset):
    return dataset.split("/")[0] if dataset.startswith(("ape2d/", "pdearena/")) else dataset


def verify_report(report, manifest):
    expected = {r["case_id"]: (r["dataset"], r["n_steps_out"])
                for r in manifest["cases"] if r["split"] == "test"}
    cases = report["cases"]
    actual = {r["case_id"]: (r["dataset"], len(r["vrmse_by_step"])) for r in cases}
    if (report["contract"] != CONTRACT or report["n_cases"] != 1085 or len(cases) != 1085
            or actual != expected or report["n_failed"] or any(r["failed"] for r in cases)):
        raise ValueError("historical report must cover the complete canonical test split")
    values = defaultdict(list)
    for row in cases:
        if not all(math.isfinite(x) and 0 <= x <= 10 for x in row["vrmse_by_step"]):
            raise ValueError("invalid archived rollout error")
        value = math.fsum(row["vrmse_by_step"]) / len(row["vrmse_by_step"])
        if not math.isclose(value, row["vrmse"], rel_tol=0, abs_tol=1e-12):
            raise ValueError("archived case mean does not match its leads")
        values[row["dataset"]].append(value)
    groups = defaultdict(list)
    for dataset, errors in values.items():
        average = math.fsum(errors) / len(errors)
        published = report["datasets"][dataset]
        if published["n_cases"] != len(errors) or not math.isclose(
                average, published["vrmse"], rel_tol=0, abs_tol=1e-12):
            raise ValueError("archived dataset mean does not match its cases")
        groups[simulation_group(dataset)].append(average)
    reported = {simulation_group(name): stats for name, stats in report["groups"].items()}
    if set(reported) != set(groups) or len(groups) != 4 or len(report["groups"]) != 4:
        raise ValueError("historical report must provide the four canonical groups")
    for name, values in groups.items():
        average = math.fsum(values) / len(values)
        stats = reported[name]
        if (stats["n_datasets"] != len(values)
                or not math.isclose(stats["vrmse"], average, rel_tol=0, abs_tol=1e-12)
                or not math.isclose(stats["reward"], reward_from_vrmse(average), rel_tol=0, abs_tol=1e-12)):
            raise ValueError("archived group score does not match its datasets")
    published_reward = report["reward"]
    if not math.isclose(published_reward, math.fsum(r["reward"] for r in reported.values()) / 4,
                        rel_tol=0, abs_tol=1e-12):
        raise ValueError("archived reward does not match the four-group mean")
    return report


def load_receipt(sealed, original, manifest, expected_manifest_sha, receipt, receipt_sha, report_path):
    if hash_file(manifest) != expected_manifest_sha:
        raise ValueError("legacy evaluation requires the canonical simulation manifest")
    if any(path.resolve().is_relative_to(original.resolve()) for path in (receipt, report_path)):
        raise ValueError("historical receipts and reports must be supplied outside the submission")
    if hash_file(receipt) != receipt_sha:
        raise ValueError("operator receipt checksum mismatch")
    info = read_json(receipt)
    if (info.get("schema") != SCHEMA or not isinstance(info.get("archive"), str)
            or not info["archive"].startswith("https://")
            or info.get("package_sha256") != package_id(sealed)
            or info.get("simulation_manifest_sha256") != expected_manifest_sha
            or info.get("simulation_scorer_sha256") != ORIGINAL_SCORER_SHA256
            or info.get("report_sha256") != hash_file(report_path)):
        raise ValueError("receipt does not bind this package, canonical protocol and archival report")
    model = read_json(sealed / "model_manifest.json")
    if model.get("contract") != CONTRACT or model.get("context_frames") != 4 or model.get("pretrained_assets") != []:
        raise ValueError("incompatible historical rollout manifest")
    return verify_report(read_json(report_path), read_json(manifest))
