#!/usr/bin/env python3
"""Build the decontaminated UniRef50 pretraining subset for protein-sequence-modeling.

Usage:
    build_pretrain_subset.py TARGET_DIRECTORY [--size 1000000] [--uniref50 PATH]

TARGET_DIRECTORY must already hold the converted PEER views (run materialize.sh
first) — the eval sequences are read from them to build the decontamination
query set. Writes:

    <target>/public/development/pretrain/uniref50_subset.fasta
    <target>/public/development/pretrain/manifest.json

Two properties this script exists to enforce, both of which are easy to get
wrong by hand:

1. **uniref50.fasta.gz is sorted by sequence length, descending.** Taking the
   first N records yields a corpus whose median length is ~8,000 residues —
   nothing like the proteins PEER asks about. We reservoir-sample over the whole
   stream with a fixed seed instead.
2. The default exact policy excludes full-length matches to held-out sequences
   from all eleven tasks, counting each chain of a pair independently. Similar
   sequences can remain. Use --exact-audit to report exact overlap by task.

Only --filter identity50 and the full three-policy --audit require MMseqs2.
"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TASKS = ("proteingym_zero_shot", "proteingym_supervised", "flip2", "solubility",
         "subcellular_localization", "binary_localization", "fold",
         "secondary_structure", "yeast_ppi", "human_ppi", "ppi_affinity")
PAIR_TASKS = {"yeast_ppi", "human_ppi", "ppi_affinity"}
MIN_LENGTH = 30
MAX_LENGTH = 1024
SEED = 20260902
# The UniProt URL below always serves the *current* UniRef release (replaced
# every eight weeks), so the file is pinned here by release, size and SHA-256
# and the build fails closed on drift. Older releases are only available as the
# combined uniref<release>.tar.gz under previous_releases/; see --allow-drift.
PINNED_RELEASE = "2026_03"
PINNED_SIZE = 8_780_552_383
PINNED_SHA256 = "95bdf597d2f892295b5aa2925f5da593e1f2e1fcd7a0a4f5e66b9f1c2e83290d"
PINNED_URL = ("https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/"
              "uniref50.fasta.gz")
PREVIOUS_RELEASES = ("https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/"
                     f"release-{PINNED_RELEASE}/uniref/uniref{PINNED_RELEASE}.tar.gz")
# ESM-2's own decontamination settings (Lin et al. 2023, Appendix A.1.1).
MMSEQS_ARGS = ["--min-seq-id", "0.5", "--alignment-mode", "3", "-c", "0.8",
               "--cov-mode", "0", "--max-seqs", "300", "-s", "7"]


def verify_pinned_source(source, allow_drift=False):
    """Check the UniRef50 file against the pinned release; fail closed on drift."""
    if not source.is_file():
        return {"sha256": None, "size": None, "matches_pin": False}
    size = source.stat().st_size
    digest = None
    if size == PINNED_SIZE:
        print(f"verifying {source} against pinned UniRef50 {PINNED_RELEASE}", flush=True)
        digest = sha256(source)
    matches = size == PINNED_SIZE and digest == PINNED_SHA256
    if matches:
        print(f"  UniRef50 {PINNED_RELEASE} verified", flush=True)
        return {"sha256": digest, "size": size, "matches_pin": True}
    message = (f"{source} is not the pinned UniRef50 {PINNED_RELEASE} release "
               f"(expected {PINNED_SIZE:,} bytes / sha256 {PINNED_SHA256[:16]}…, "
               f"got {size:,} bytes"
               + (f" / {digest[:16]}…" if digest else "") + ").\n"
               f"UniProt replaces {PINNED_URL} every release; the pinned file is "
               f"inside {PREVIOUS_RELEASES} once it leaves the current slot.\n"
               "Pass --allow-drift to build from this file anyway; the resulting "
               "corpus and any numbers trained on it are not comparable to the "
               "shipped references.")
    if not allow_drift:
        raise SystemExit(message)
    print("WARNING: " + message, file=sys.stderr, flush=True)
    return {"sha256": digest or sha256(source), "size": size, "matches_pin": False}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def read_fasta(handle):
    identifier, chunks = None, []
    for line in handle:
        if line.startswith(">"):
            if identifier is not None:
                yield identifier, "".join(chunks)
            identifier, chunks = line[1:].split(None, 1)[0], []
        else:
            chunks.append(line.strip())
    if identifier is not None:
        yield identifier, "".join(chunks)


def reservoir_sample(source, size, seed=SEED):
    """Uniform sample of `size` records over a stream of unknown length."""
    rng = random.Random(seed)
    reservoir = []
    seen = considered = 0
    opener = gzip.open if str(source).endswith(".gz") else open
    with opener(source, "rt") as handle:
        for identifier, sequence in read_fasta(handle):
            seen += 1
            if not MIN_LENGTH <= len(sequence) <= MAX_LENGTH:
                continue
            considered += 1
            if len(reservoir) < size:
                reservoir.append((identifier, sequence))
            else:
                index = rng.randrange(considered)
                if index < size:
                    reservoir[index] = (identifier, sequence)
            if seen % 5_000_000 == 0:
                print(f"  scanned {seen:,} records, {considered:,} in range", flush=True)
    print(f"  scanned {seen:,} records total, {considered:,} within "
          f"[{MIN_LENGTH},{MAX_LENGTH}], sampled {len(reservoir):,}", flush=True)
    return reservoir, seen, considered


def peer_eval_sequences(target):
    """Every sequence in the held-out eval view — the contamination query set."""
    verifier = target / "public" / "verifier"
    manifest = json.loads((verifier / "manifest.json").read_text())
    sequences = {}
    for task in TASKS:
        path = verifier / f"{task}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}; run materialize.sh first")
        if sha256(path) != manifest["files"][path.name]:
            raise ValueError(f"Verifier input drift: {task}")
        with path.open() as handle:
            for line in handle:
                row = json.loads(line)
                features = row["features"]
                parts = ([features["sequence_a"], features["sequence_b"]]
                         if task in PAIR_TASKS else [features["sequence"]])
                for index, sequence in enumerate(parts):
                    sequences[f"{row['example_id']}#{index}"] = sequence
    return sequences


def write_fasta(path, records):
    with path.open("w") as handle:
        for identifier, sequence in records:
            handle.write(f">{identifier}\n")
            for start in range(0, len(sequence), 60):
                handle.write(sequence[start:start + 60] + "\n")


def stream_all(source, destination):
    """Write every in-range sequence to `destination`, without buffering in RAM.

    For `--all` there is nothing to sample, and holding 37M sequences as Python
    strings would cost ~12 GB for no reason.
    """
    seen = kept = residues = 0
    opener = gzip.open if str(source).endswith(".gz") else open
    with opener(source, "rt") as handle, destination.open("w") as out:
        for identifier, sequence in read_fasta(handle):
            seen += 1
            if MIN_LENGTH <= len(sequence) <= MAX_LENGTH:
                kept += 1
                residues += len(sequence)
                out.write(f">{identifier}\n")
                for start in range(0, len(sequence), 60):
                    out.write(sequence[start:start + 60] + "\n")
            if seen % 5_000_000 == 0:
                print(f"  scanned {seen:,} records, {kept:,} in range", flush=True)
    print(f"  scanned {seen:,} records total, {kept:,} within "
          f"[{MIN_LENGTH},{MAX_LENGTH}], {residues:,} residues", flush=True)
    return seen, kept


def filter_fasta(source, destination, drop):
    """Copy `source` to `destination`, omitting records whose id is in `drop`."""
    lengths = []
    with source.open() as handle, destination.open("w") as out:
        for identifier, sequence in read_fasta(handle):
            if identifier in drop:
                continue
            lengths.append(len(sequence))
            out.write(f">{identifier}\n")
            for start in range(0, len(sequence), 60):
                out.write(sequence[start:start + 60] + "\n")
    lengths.sort()
    return lengths


def contaminated_ids(query, eval_sequences, workdir, threads=None):
    """UniRef50 ids in the `query` FASTA matching any PEER eval sequence at >=50%."""
    if shutil.which("mmseqs") is None:
        raise SystemExit(
            "mmseqs not found on PATH. This policy or audit requires the "
            "MMseqs2 search.\n"
            "Install with: conda install -c bioconda mmseqs2")
    targets = workdir / "peer_eval.fasta"
    write_fasta(targets, sorted(eval_sequences.items()))
    result = workdir / "hits.tsv"
    command = ["mmseqs", "easy-search", str(query), str(targets), str(result),
               str(workdir / "tmp"), *MMSEQS_ARGS,
               "--format-output", "query,target,fident,alnlen"]
    if threads:
        command += ["--threads", str(threads)]
    print("  running: " + " ".join(command), flush=True)
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    hits = defaultdict(set)
    with result.open() as handle:
        for line in handle:
            fields = line.split("\t")
            hits[fields[0]].add(fields[1])
    return hits


def exact_hits(candidates, sequences):
    """Full sequence equality, independent of MMseqs prefiltering and hit limits."""
    by_sequence = defaultdict(list)
    for target, sequence in sequences.items():
        by_sequence[sequence].append(target)
    hits = {}
    with candidates.open() as source:
        for identifier, sequence in read_fasta(source):
            if sequence in by_sequence:
                hits[identifier] = by_sequence[sequence]
    return hits


def overlap_report(sequences, exact, strict=None):
    """Count distinct candidate IDs and downstream sequences, including shared hits."""
    tasks = {task: set() for task in TASKS}
    for target, sequence in sequences.items():
        tasks[target.split("/")[0]].add(sequence)
    report = {}
    matchers = {"exact": exact}
    if strict is not None:
        matchers["identity50"] = strict
    for mode, removed in {"unfiltered": {}, **matchers}.items():
        per_task = {task: {"unique_eval_sequences": len(seqs)} for task, seqs in tasks.items()}
        for criterion, matches in matchers.items():
            candidates = defaultdict(set)
            matched = defaultdict(set)
            for identifier, targets in matches.items():
                if identifier in removed:
                    continue
                for target in targets:
                    task = target.split("/")[0]
                    candidates[task].add(identifier)
                    matched[task].add(sequences[target])
            for task, counts in per_task.items():
                counts[criterion] = {"candidates": len(candidates[task]),
                                     "eval_sequences": len(matched[task])}
        report[mode] = {"removed": len(removed), "tasks": per_task}
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("target", type=lambda x: Path(x).resolve())
    parser.add_argument("--size", type=int, default=5_000_000,
                        help="sequences to sample before decontamination (default 5,000,000)")
    parser.add_argument("--all", action="store_true",
                        help="use every in-range sequence instead of sampling "
                             "(the default corpus; streams rather than buffering)")
    parser.add_argument("--uniref50", type=Path,
                        help="local uniref50.fasta[.gz]; downloaded to <target>/cache if omitted")
    parser.add_argument("--release-note", type=Path,
                        help="uniref50.release_note recording the UniRef release")
    parser.add_argument("--workdir", type=Path,
                        help="scratch for candidates + MMseqs temporaries; put this "
                             "on fast node-local storage for the --all build")
    parser.add_argument("--allow-drift", action="store_true",
                        help="build from a uniref50.fasta.gz that is not the pinned "
                             f"{PINNED_RELEASE} release (results are then not "
                             "comparable to the shipped references)")
    parser.add_argument("--threads", type=int,
                        help="threads for the MMseqs2 search (default: mmseqs decides)")
    parser.add_argument("--filter", choices=("unfiltered", "exact", "identity50"),
                        default="exact", help="pretraining removal policy (default: exact)")
    diagnostics = parser.add_mutually_exclusive_group()
    diagnostics.add_argument("--audit", type=Path, help="private comparison of all three policies")
    diagnostics.add_argument("--exact-audit", type=Path, help="compare unfiltered and exact only")
    args = parser.parse_args()

    audit = args.audit or args.exact_audit
    if audit and audit.resolve().is_relative_to(args.target / "public"):
        parser.error("write overlap diagnostics outside public views")
    if args.workdir and args.workdir.resolve().is_relative_to(args.target / "public"):
        parser.error("scratch contains hidden sequences, choose a non-public directory")
    source = args.uniref50
    if source is None:
        cache = args.target / "cache"
        cache.mkdir(parents=True, exist_ok=True)
        source = cache / "uniref50.fasta.gz"
        if not source.is_file():
            raise SystemExit(
                f"{source} not found. Download it first (~8.2 GiB):\n"
                "  curl -O https://ftp.uniprot.org/pub/databases/uniprot/uniref/"
                "uniref50/uniref50.fasta.gz\n"
                "  curl -O https://ftp.uniprot.org/pub/databases/uniprot/uniref/"
                "uniref50/uniref50.release_note")

    pinned = verify_pinned_source(source, allow_drift=args.allow_drift)

    destination = args.target / "public" / "development" / "pretrain"
    destination.mkdir(parents=True, exist_ok=True)
    corpus = destination / "uniref50_subset.fasta"

    print("collecting PEER eval sequences for decontamination", flush=True)
    eval_sequences = peer_eval_sequences(args.target)
    print(f"  {len(eval_sequences):,} held-out sequences", flush=True)

    scratch = args.workdir or args.target / "work"
    scratch.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="peer-decontam-", dir=scratch))
    try:
        candidates = workdir / "candidates.fasta"
        if args.all:
            print(f"streaming every in-range sequence from {source}", flush=True)
            scanned, count = stream_all(source, candidates)
            sampling = {"method": "all-in-range", "min_length": MIN_LENGTH,
                        "max_length": MAX_LENGTH, "records_scanned": scanned,
                        "records_in_range": count}
        else:
            print(f"reservoir-sampling {args.size:,} sequences from {source}", flush=True)
            sampled, scanned, in_range = reservoir_sample(source, args.size)
            sampled.sort()
            write_fasta(candidates, sampled)
            del sampled
            sampling = {"method": "reservoir", "seed": SEED, "requested": args.size,
                        "min_length": MIN_LENGTH, "max_length": MAX_LENGTH,
                        "records_scanned": scanned, "records_in_range": in_range}

        exact, strict = {}, {}
        if audit or args.filter == "exact":
            exact = exact_hits(candidates, eval_sequences)
        if args.audit or args.filter == "identity50":
            strict = contaminated_ids(candidates, eval_sequences, workdir, args.threads)
        removed = {"unfiltered": {}, "exact": exact, "identity50": strict}[args.filter]
        if audit:
            comparison = overlap_report(eval_sequences, exact, strict if args.audit else None)
            total = count if args.all else min(args.size, in_range)
            for result in comparison.values():
                result["retained"] = total - result["removed"]
            audit.parent.mkdir(parents=True, exist_ok=True)
            report = {
                "source_sha256": pinned["sha256"], "sampling": sampling,
                "verifier_sha256": sha256(args.target / "public/verifier/manifest.json"),
                "candidates": total, "policies": comparison,
            }
            if args.audit:
                report["mmseqs_version"] = subprocess.check_output(["mmseqs", "version"], text=True).strip()
                report["mmseqs_args"] = MMSEQS_ARGS
            write_json(audit, report)
        print(f"  removed {len(removed):,} contaminated sequences", flush=True)
        lengths = filter_fasta(candidates, corpus, removed)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    residues = sum(lengths)
    kept = lengths
    # The current-release note leaves its version field blank ("Release: , --"),
    # so the source SHA-256 below is the only thing that actually pins a build.
    release = None
    if args.release_note and args.release_note.is_file():
        release = args.release_note.read_text().strip()
    write_json(destination / "manifest.json", {
        "schema": "peer-protein-pretrain/v1",
        "source": "UniRef50",
        "source_release_note": release,
        "source_sha256": pinned["sha256"],
        "source_size": pinned["size"],
        "pinned_release": PINNED_RELEASE if pinned["matches_pin"] else None,
        "sampling": sampling,
        "decontamination": {"policy": args.filter,
                            "tool": {"unfiltered": None, "exact": "sequence equality",
                                     "identity50": "mmseqs easy-search"}[args.filter],
                            "args": MMSEQS_ARGS if args.filter == "identity50" else [],
                            "query_sequences": len(eval_sequences),
                            "removed": len(removed)},
        "files": {corpus.name: sha256(corpus)},
        "sequences": len(kept),
        "residues": residues,
        "length": {"mean": residues / len(kept) if kept else 0,
                   "median": lengths[len(lengths) // 2] if lengths else 0,
                   "min": lengths[0] if lengths else 0,
                   "max": lengths[-1] if lengths else 0},
    })
    print(f"wrote {len(kept):,} sequences / {residues:,} residues to {corpus}")


if __name__ == "__main__":
    main()
