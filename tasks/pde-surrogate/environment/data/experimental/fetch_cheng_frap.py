"""Materialize selected independent FRAP acquisitions from the Figure 1 ZIP."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from zipfile import ZipFile


SOURCE = "https://zenodo.org/api/records/7963395/files/Figure_1.zip/content"
TOTAL = 1270777445
INDEX_TAIL_BYTES = 262144
CHUNK_BYTES = 8 * 2**20
WELLS = {
    "B4": (105, 106),
    "B5": (103, 104),
}


def selected(member):
    name = member["name"]
    match = re.fullmatch(r"Figure 1/B-D/plate 2 well ([A-Z]\d+).*:AcquisitionSequence_(\d+)\.tif", name)
    if match and match[1] in WELLS:
        pair = WELLS[match[1]]
        sequence = int(match[2])
        if sequence in pair:
            stage = "before" if sequence == pair[0] else "after"
            return f"{match[1]}_{stage}"
    return None


def ensure_index(root):
    saved = root / "cheng-figure1-members.json"
    tail = root / "cheng-figure1-tail.zip"
    if saved.is_file() and tail.is_file():
        return json.loads(saved.read_text())
    start = TOTAL - INDEX_TAIL_BYTES
    download_ranges(tail, tail.with_suffix(".headers"), start, TOTAL - 1)
    sparse = root / "cheng-figure1-index-sparse.zip"
    try:
        with sparse.open("wb") as file:
            file.seek(start)
            file.write(tail.read_bytes())
        with ZipFile(sparse) as archive:
            rows = [
                {"name": entry.filename, "offset": entry.header_offset, "raw_bytes": entry.file_size,
                 "archive_bytes": entry.compress_size, "crc32": f"{entry.CRC:08x}"}
                for entry in archive.infolist()
            ]
    finally:
        sparse.unlink(missing_ok=True)
    saved.write_text(json.dumps(rows, indent=2) + "\n")
    return rows


def download_ranges(part, headers, start, stop):
    requested = stop - start + 1
    pattern = rf"(?im)^content-range: bytes {start}-{stop}/{TOTAL}\s*$"
    if part.exists() and (not headers.is_file() or not re.search(pattern, headers.read_text())):
        part.unlink()
    ready = part.stat().st_size if part.exists() else 0
    if ready > requested:
        raise ValueError(f"Unexpected saved prefix length for {part.name}")
    # Record which archive offset the locally assembled prefix represents.
    headers.write_text(f"Content-Range: bytes {start}-{stop}/{TOTAL}\n")
    stalled = 0
    chunk_file = part.with_suffix(".chunk")
    response_headers = part.with_suffix(".chunk-headers")
    while ready < requested:
        next_byte = start + ready
        last_byte = min(next_byte + CHUNK_BYTES - 1, stop)
        chunk_file.unlink(missing_ok=True)
        response_headers.unlink(missing_ok=True)
        limit = last_byte - next_byte + 1
        url = f"{SOURCE}?sample={next_byte}-{last_byte}"
        result = subprocess.run(
            [
                "curl", "-fLsS", "--connect-timeout", "12", "--max-time", "105",
                "--max-filesize", str(limit), "--range", f"{next_byte}-{last_byte}",
                "-D", str(response_headers), "-o", str(chunk_file), url,
            ],
            check=False, capture_output=True, text=True,
        )
        response_pattern = rf"(?im)^content-range: bytes {next_byte}-{last_byte}/{TOTAL}\s*$"
        received = chunk_file.stat().st_size if chunk_file.exists() else 0
        if response_headers.is_file() and re.search(response_pattern, response_headers.read_text()) and 0 < received <= limit:
            with part.open("ab") as prefix, chunk_file.open("rb") as chunk:
                shutil.copyfileobj(chunk, prefix, length=2**20)
            ready += received
            stalled = 0
        else:
            stalled += 1
        if result.returncode:
            print(f"{part.name} {ready}/{requested}: {result.stderr.strip()}", flush=True)
        if stalled == 5:
            raise RuntimeError(f"No successful HTTP ranges for {part.name} at byte {next_byte}")
    chunk_file.unlink(missing_ok=True)
    response_headers.unlink(missing_ok=True)


def fetch(root, member, label):
    part = root / f"{label}.compressed"
    headers = root / f"{label}.headers"
    start, stop = member["offset"], member["stop"] - 1
    asset = root / (f"{label}.txt" if member["name"].endswith(".txt") else f"{label}.tif")
    download_ranges(part, headers, start, stop)
    with (root.parent / "cheng-figure1-tail.zip").open("rb") as stream:
        tail = stream.read()
    if len(tail) != INDEX_TAIL_BYTES:
        raise ValueError("Unexpected central directory range length")
    zipped = root / f"{label}.sparse.zip"
    with zipped.open("wb") as output:
        output.seek(start)
        with part.open("rb") as payload:
            shutil.copyfileobj(payload, output, length=2**20)
        output.seek(TOTAL - len(tail))
        output.write(tail)
    digest = hashlib.sha256()
    with ZipFile(zipped) as archive, archive.open(member["name"]) as source, asset.open("wb") as target:
        while chunk := source.read(2**20):
            digest.update(chunk)
            target.write(chunk)
    if asset.stat().st_size != member["raw_bytes"]:
        raise ValueError(f"Unexpected TIFF member length for {label}")
    zipped.unlink()
    part.unlink()
    print(f"CRC verified {asset.name} with {asset.stat().st_size} bytes", flush=True)
    return {**member, "local_name": asset.name, "sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    args = parser.parse_args()
    root = args.sources / "cheng-frap-samples"
    root.mkdir(parents=True, exist_ok=True)
    members = sorted(ensure_index(args.sources), key=lambda row: row["offset"])
    tasks = []
    for current, following in zip(members, members[1:]):
        label = selected(current)
        if label is not None:
            tasks.append(({**current, "stop": following["offset"]}, label))
    expected = 2 * len(WELLS)
    if len(tasks) != expected:
        raise ValueError("Selected experimental wells are incomplete")
    with ThreadPoolExecutor(max_workers=3) as pool:
        receipts = list(pool.map(lambda pair: fetch(root, *pair), tasks))
    (root / "source-receipt.json").write_text(json.dumps(receipts, indent=2) + "\n")


if __name__ == "__main__":
    main()
