"""Replay public diagnostics with the historical grader in a full Git checkout."""
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REVISION = "5de32a4bbb16a522bb1481f9e94aec9ac2a4d864"
METRICS_SHA256 = "b90730b92c6d651f0134812f086e6b219848aba3b606deceb4d0cd8a06c69239"


def historical_metrics():
    source = subprocess.check_output(
        ["git", "show", f"{REVISION}:tasks/protein-sequence-modeling/tests/metrics.py"],
        cwd=HERE,
    )
    if hashlib.sha256(source).hexdigest() != METRICS_SHA256:
        raise ValueError("Historical grader checksum mismatch")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "metrics.py"
        path.write_bytes(source)
        return runpy.run_path(str(path))


def normalized(score, trivial, frontier):
    # Archived leaderboard branch for a frontier strictly above the control.
    if not 0 <= trivial < frontier < 1:
        raise ValueError("Invalid calibration anchors")
    if score <= frontier:
        return max(0, 0.5 * (score - trivial) / (frontier - trivial))
    return 0.5 + 0.5 * (score - frontier) / (1 - frontier)


def replay(data):
    metrics = historical_metrics()
    rows = data["tasks"]
    if set(rows) != set(metrics["TASKS"]):
        raise ValueError("Expected exactly the historical task set")
    details = {
        name: {"skill": metrics["task_skill"](name, {row["metric"]: row["value"]})}
        for name, row in rows.items()
    }
    result = metrics["aggregate_pillars"](details)
    trivial, frontier = data["trivial"], data["frontier"]
    result["delta"] = result["score"] - frontier
    result["normalized_replay"] = normalized(result["score"], trivial, frontier)
    result["normalized_frontier"] = normalized(frontier, trivial, frontier)
    return result


if __name__ == "__main__":
    fixture = json.loads((HERE / "legacy.json").read_text())
    result = replay(fixture)
    print(json.dumps(result, indent=2))
    if (abs(result["score"] - 0.6126067520470132) > 1e-12
            or abs(result["normalized_replay"] - 0.5000056380406439) > 1e-12
            or result["normalized_frontier"] != 0.5):
        raise SystemExit("Legacy reference replay changed")
