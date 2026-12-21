"""Materialize the bytes of the canonical sources listed by the training and evaluation locks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import time
from urllib.parse import quote

def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

def fetch(root, row):
    destination = root / row["source"] / row["file"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size != row["bytes"] or digest(destination) != row["sha256"]:
            raise ValueError(f"existing source is corrupt: {destination}")
        print("verified", row["source"], row["file"], flush=True)
        return
    partial = destination.with_name(destination.name + ".partial")
    url = f"https://huggingface.co/datasets/{row['repo']}/resolve/{row['revision']}/{quote(row['file'])}"
    stalled = 0
    received = partial.stat().st_size if partial.exists() else 0
    while received < row["bytes"] and stalled < 5:
        resume = ["--continue-at", "-"] if received else []
        # A fresh signed URL is needed for each resumed byte range.
        url_attempt = f"{url}?download=true&resume={received}" if received else url
        result = subprocess.run(
            ["curl", "--fail", "--location", "--silent", "--show-error", "--connect-timeout", "30",
             "--speed-limit", "1024", "--speed-time", "60", "--max-time", "2400", *resume,
             "--output", str(partial), url_attempt], capture_output=True, text=True,
        )
        size = partial.stat().st_size if partial.exists() else 0
        if result.returncode:
            print("retry", row["file"], result.returncode, result.stderr.strip(), flush=True)
        stalled = 0 if size > received else stalled + 1
        received = size
        if stalled:
            time.sleep(stalled)
    if received != row["bytes"] or digest(partial) != row["sha256"]:
        raise ValueError(f"download bytes/hash mismatch: {destination}")
    partial.rename(destination)
    print("verified", row["source"], row["file"], flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock",type=Path)
    parser.add_argument("cache",type=Path)
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    rows=json.loads(args.lock.read_text())["files"]
    # Dispatch the largest files first to avoid leaving one giant final tail.
    with ThreadPoolExecutor(args.workers) as pool:
        tasks=[pool.submit(fetch,args.cache,r) for r in sorted(rows,key=lambda r:-r["bytes"])]
        errors=[]
        for job in tasks:
            try:
                job.result()
            except Exception as error:
                errors.append(str(error))
                print("unverified",error,flush=True)
        if errors:
            raise SystemExit(f"{len(errors)} source files are unverified")

if __name__=="__main__":
    main()
