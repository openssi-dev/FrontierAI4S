"""Operator-side continuous validation with an isolated evaluator and cached results."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate
from files import hash_file, read_json
from verifier.legacy import package_id
from verifier.simulation import seal_package
from provenance import validate_submission

TICKET = re.compile("[0-9a-f]{32}")


def reply(path, payload):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(payload, stream)
        pending = Path(stream.name)
    pending.chmod(0o644)
    pending.replace(path)


def serve(queue, simulation, experiment, ledger, timeout, once=False, scratch=None, enable=False):
    queue, simulation, experiment, ledger = (p.resolve() for p in (queue, simulation, experiment, ledger))
    operator_roots = (simulation, experiment, ledger)
    if any(p.is_relative_to(queue) or queue.is_relative_to(p) for p in operator_roots):
        raise ValueError("operator data and reports require separate custody from the mailbox")
    lock = read_json(evaluate.LOCK)
    sim_identity = hash_file(simulation / "input" / "index.json")
    exp_identity = hash_file(experiment / "manifest.json")
    if (sim_identity != lock["simulation_validation_index_sha256"]
            or exp_identity != lock["roles"]["validation"]["experiment_sha256"]):
        raise ValueError("the broker requires only the two pinned validation views")
    identity = sim_identity + exp_identity
    ledger.mkdir(mode=0o700, parents=True, exist_ok=True)
    reports = ledger / "reports"
    reports.mkdir(mode=0o700, exist_ok=True)
    inbox, responses = queue / "inbox", queue / "responses"
    if not enable and not (responses / "enabled").is_file():
        raise ValueError("validation mailbox is disabled")
    with (ledger / "broker.lock").open("a") as guard, sqlite3.connect(ledger / "results.db") as db:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db.execute("CREATE TABLE IF NOT EXISTS results (identity TEXT, package TEXT, reply TEXT, "
                   "PRIMARY KEY(identity, package))")
        if enable:
            evaluate.verified_mode(simulation, experiment, ledger)
            (responses / "enabled").touch()
        while True:
            for request in sorted(inbox.iterdir()):
                response = responses / (request.name + ".json")
                if not TICKET.fullmatch(request.name) or not request.is_dir() or request.is_symlink() or response.exists():
                    continue
                with tempfile.TemporaryDirectory(dir=ledger) as temp:
                    sealed = Path(temp) / "sealed"
                    try:
                        error = seal_package(request, sealed)
                        if error:
                            raise ValueError(error)
                        validate_submission(sealed)
                        digest = package_id(sealed)
                    except (ValueError, OSError):
                        reply(response, {"status": "invalid submission"})
                        continue
                    cached = db.execute("SELECT reply FROM results WHERE identity=? AND package=?",
                                        (identity, digest)).fetchone()
                    if cached:
                        reply(response, json.loads(cached[0]))
                        continue
                    with tempfile.TemporaryDirectory(prefix=digest + "-", dir=ledger) as result:
                        options = evaluate.parser().parse_args([
                            "--mode", "combined", "--split", "validation", "--submission", str(sealed),
                            "--staged-simulation", str(simulation), "--experiment", str(experiment),
                            "--output", str(Path(result) / "report"), "--timeout", str(timeout),
                            *([] if scratch is None else ["--scratch", str(scratch)]),
                        ])
                        try:
                            report = evaluate.verify(options)
                            ok = all(r["determinism_passed"] and not r["n_failed"]
                                     for r in (report["simulation"], report["experimental"]))
                            payload = ({"status": "scored", "reward": round(report["reward"], 3)}
                                       if ok else {"status": "ineligible"})
                            Path(result, "report").rename(reports / Path(result).name)
                        except (OSError, RuntimeError, ValueError) as exc:
                            (ledger / (digest + ".error")).write_text(str(exc) + "\n")
                            reply(response, {"status": "unavailable"})
                            continue
                    db.execute("INSERT INTO results VALUES (?, ?, ?)", (identity, digest, json.dumps(payload)))
                    db.commit()
                    reply(response, payload)
            if once:
                return
            time.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("queue", "simulation", "experiment", "ledger", "scratch"):
        parser.add_argument("--" + arg, type=Path, required=arg != "scratch")
    parser.add_argument("--timeout", type=float, default=14400)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--enable", action="store_true", help="signal readiness after validation checks")
    args = parser.parse_args()
    serve(args.queue, args.simulation, args.experiment, args.ledger, args.timeout, args.once, args.scratch, args.enable)
