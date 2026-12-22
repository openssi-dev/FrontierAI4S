"""Publish a validation candidate to the one-run mailbox and print its request ID."""
import argparse
from pathlib import Path
import secrets
import shutil
import tempfile

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("submission", type=Path, nargs="?", default=Path("/workspace/submission"))
    p.add_argument("--inbox", type=Path, default=Path("/workspace/feedback/inbox"))
    a = p.parse_args()
    if not (a.inbox.parent / "responses" / "enabled").is_file():
        p.error("validation feedback is disabled for this run")
    ticket = secrets.token_hex(16)
    with tempfile.TemporaryDirectory(dir=a.inbox, prefix=".staging-") as tmp:
        stage = Path(tmp) / "package"
        shutil.copytree(a.submission, stage, symlinks=True)
        stage.rename(a.inbox / ticket)
    print(ticket)
