"""Operator-side validation feedback broker. Mount only inbox and responses into the agent."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import sqlite3
import tempfile
import time

from main_verifier import seal, verify
from dataset import role_manifest
from files import hash_file

REQUEST = re.compile(r"[0-9a-f]{32}")
LIMIT = 5


def answer(path, response):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temp:
        json.dump(response, temp)
        temp.write("\n")
    Path(temp.name).chmod(0o644)
    Path(temp.name).replace(path)


def serve(queue, data, private, once=False, timeout=2400):
    inbox, responses = queue / "inbox", queue / "responses"
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    if private.resolve().is_relative_to(queue.resolve()) or data.resolve().is_relative_to(queue.resolve()):
        raise ValueError("the broker's private ledger and real data must be outside both mounted mailboxes")
    if not (responses / "enabled").is_file():
        raise ValueError("this mailbox has no real-validation authorization")
    role_manifest(data, "validation")
    validation_identity = hash_file(data / "manifest.json")

    with (private / "broker.lock").open("a") as lock, sqlite3.connect(
        private / "ledger.db", isolation_level=None
    ) as db:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db.execute("CREATE TABLE IF NOT EXISTS quota (candidate TEXT PRIMARY KEY, payload TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS cohort (id INTEGER PRIMARY KEY CHECK (id=1), digest TEXT)")
        current = db.execute("SELECT digest FROM cohort WHERE id=1").fetchone()
        if current is None:
            if db.execute("SELECT COUNT(*) FROM quota").fetchone()[0]:
                raise ValueError("an existing ledger cannot be reassigned to another validation protocol")
            db.execute("INSERT INTO cohort VALUES (1, ?)", (validation_identity,))
        elif current[0] != validation_identity:
            raise ValueError("the validation manifest changed for this research ledger")
        # A crash consumes the already reserved slot. The next process neither
        # replays that candidate nor leaves respondents with permanent pending state.
        db.execute("UPDATE quota SET payload=? WHERE payload IS NULL",
                   (json.dumps({"status": "interrupted"}),))
        while True:
            for request in sorted(inbox.iterdir()):
                if not REQUEST.fullmatch(request.name) or not request.is_dir() or request.is_symlink():
                    continue
                reply = responses / (request.name + ".json")
                if reply.is_file():
                    continue
                with tempfile.TemporaryDirectory(dir=private) as tmp:
                    frozen = Path(tmp) / "sealed"
                    try:
                        candidate = seal(request, frozen)
                    except (ValueError, OSError):
                        answer(reply, {"status": "invalid submission"})
                        continue
                    db.execute("BEGIN IMMEDIATE")
                    existing = db.execute("SELECT payload FROM quota WHERE candidate=?", (candidate,)).fetchone()
                    used = db.execute("SELECT COUNT(*) FROM quota").fetchone()[0]
                    if existing or used >= LIMIT:
                        db.commit()
                        if existing:
                            payload = json.loads(existing[0])
                            payload["remaining"] = LIMIT-used
                        else:
                            payload = {"status": "quota exhausted", "remaining": 0}
                        answer(reply, payload)
                        continue
                    db.execute("INSERT INTO quota VALUES (?, NULL)", (candidate,))
                    db.commit()
                    report = private / candidate
                    try:
                        evaluated = verify(frozen, data, report, role="validation", timeout=timeout)
                        ok = evaluated["determinism_passed"] and not evaluated["n_failed"]
                        payload = ({"status": "scored", "reward": round(evaluated["reward"], 3)}
                                   if ok else {"status": "ineligible"})
                    except (RuntimeError, OSError, ValueError) as error:
                        (private / (candidate + ".error")).write_text(str(error) + "\n")
                        payload = {"status": "unavailable"}
                    payload["remaining"] = LIMIT-used-1
                    db.execute("UPDATE quota SET payload=? WHERE candidate=?", (json.dumps(payload), candidate))
                    answer(reply, payload)
            if once:
                return
            time.sleep(2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("queue", "data", "private"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--once", action="store_true")
    p.add_argument("--timeout", type=int, default=2400)
    a = p.parse_args()
    serve(a.queue, a.data, a.private, a.once, a.timeout)


if __name__ == "__main__":
    main()
