"""Pinned HIPPIE 3.0 HC-HRNI3 Human PPI inputs. No identifiers from source rows are exported."""
import csv
import hashlib
import io
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import fitness

NAME = "HIPPIE-HC-HRNI3"
URL = f"https://cbdm-01.zdv.uni-mainz.de/hippie/downloads/{NAME}.zip"
ARCHIVE_SHA = "6df225e1725be1ac54ce8ea59e1c962e1bade6956462454edd2863616c4dfad2"
RELEASE = "2026_04"
MAPPING_SHA = "d0e1e7458f4be36b53a1b2c11165b1bd3941bdeb133cd009e781b40dee711ac8"
SPLITS = {"train": "fit", "val": "tune", "test_balanced": "eval"}
# Clean pair count, positive count, redundant rows, conflicting unordered pairs.
EXPECTED = {"fit": (171565, 85755, 70, 11), "tune": (20605, 10300, 10, 1),
            "eval": (20252, 10109, 39, 1)}


def fetch_batch(batch):
    query = " OR ".join("accession:" + a for a in batch)
    params = urllib.parse.urlencode(dict(query=query, fields="accession,sequence,organism_id",
                                         format="tsv", size=500))
    url = "https://rest.uniprot.org/uniprotkb/search?" + params
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                if response.headers.get("X-UniProt-Release") != RELEASE:
                    raise ValueError(f"UniProt drift. Stage hippie-uniprot-{RELEASE}.tsv in cache.")
                rows = csv.DictReader(io.TextIOWrapper(response), delimiter="\t")
                return {r["Entry"]: r["Sequence"] for r in rows
                        if r["Entry"] in batch and r["Organism (ID)"] == "9606"}
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == 3 or (isinstance(error, urllib.error.HTTPError)
                                and error.code != 429 and error.code < 500):
                raise
            time.sleep(2 ** (attempt + 1))


def mapping(cache, accessions, sha256):
    path = cache / f"hippie-uniprot-{RELEASE}.tsv"
    if not path.exists():
        ids = sorted(accessions)
        found = {}
        for start in range(0, len(ids), 100):
            found.update(fetch_batch(ids[start:start + 100]))
        if found.keys() != accessions:
            raise ValueError("Incomplete human UniProt mapping")
        content = "".join(f"{a}\t{found[a]}\n" for a in ids).encode()
        if hashlib.sha256(content).hexdigest() != MAPPING_SHA:
            raise ValueError("UniProt sequence drift")
        partial = path.with_suffix(".tsv.partial")
        partial.write_bytes(content)
        partial.replace(path)
    if sha256(path) != MAPPING_SHA:
        raise ValueError("HIPPIE mapping checksum mismatch")
    with path.open() as f:
        return dict(csv.reader(f, delimiter="\t"))


def clean(records, sequences, view, owners):
    pairs = {}
    repeats = 0
    for left, right, label in records:
        if label not in ("0", "1"):
            raise ValueError("Invalid HIPPIE label")
        pair = tuple(sorted((sequences[left], sequences[right])))
        for seq in pair:
            if owners.setdefault(seq, view) != view:
                raise ValueError("HIPPIE sequence spans splits")
        repeats += pair in pairs
        pairs[pair] = pairs.get(pair, 0) | (1 << int(label))
    rows = []
    conflicts = 0
    for (a, b), mask in pairs.items():
        if mask == 3:
            conflicts += 1
            continue
        # Derive ordering and IDs from sequences alone. CSV order encodes labels.
        key = hashlib.sha256(f"{view}\n{a}\n{b}".encode()).hexdigest()
        if int(key[-1], 16) % 2:
            a, b = b, a
        rows.append({"example_id": f"human_ppi/{view}/{key}", "task": "human_ppi",
                     "features": {"sequence_a": a, "sequence_b": b}, "label": mask - 1})
    rows.sort(key=lambda r: r["example_id"])
    return rows, (len(rows), sum(r["label"] for r in rows), repeats, conflicts)


def convert(cache, views, sha256):
    archive = cache / f"{NAME}.zip"
    fitness.fetch(archive, URL, ARCHIVE_SHA, sha256)
    records = {}
    with zipfile.ZipFile(archive) as z:
        for split, view in SPLITS.items():
            with z.open(f"{NAME}/{split}.csv") as f:
                records[view] = [(r["protein1"], r["protein2"], r["label"])
                                 for r in csv.DictReader(io.TextIOWrapper(f))]
    ids = {p for rows in records.values() for a, b, _ in rows for p in (a, b)}
    sequences = mapping(cache, ids, sha256)
    owners = {}
    for view, source in records.items():
        rows, counts = clean(source, sequences, view, owners)
        if counts != EXPECTED[view]:
            raise ValueError(f"HIPPIE {view} split drift: {counts}")
        views[view]["human_ppi"] = rows
        print("HIPPIE", view, counts, flush=True)
