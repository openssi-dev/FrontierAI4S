# Materializing the protein sequence data

This file is not copied into the agent's workspace. Set `TASK_DATA_DIR` and `TASK_PRIVATE_DIR` to
the materialized root (`/path/to/peer-data`):

- the development compose mounts the entries of `public/development/` under `/workspace/data`;
- the verifier compose mounts `public/verifier/` (inputs) and `private/` (labels, grader only).

## Materialization

Stage the UniRef50 `2026_04` FASTA at `$DATA_ROOT/cache/uniref50.fasta.gz`.
Use the [UniRef50 download](https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.fasta.gz)
while it serves this release. After it changes, extract `uniref50.fasta.gz`
from [the archived release](https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/release-2026_04/uniref/uniref2026_04.tar.gz).
The builder checks the [pinned size and SHA-256](README.md#pretraining-corpus).
A matching cached FASTA can be reused directly.

Run these commands from the repository root. The default needs no MMseqs2. Set `DATA_ROOT` to
the absolute directory where you want to store the prepared data.

```bash
export DATA_ROOT=/data/protein-sequence-modeling
python3 -m pip install lmdb numpy pyarrow
bash tasks/protein-sequence-modeling/environment/data/materialize.sh "$DATA_ROOT"
python3 tasks/protein-sequence-modeling/environment/data/build_pretrain_subset.py "$DATA_ROOT" --all \
  --uniref50 "$DATA_ROOT/cache/uniref50.fasta.gz" \
  --workdir "$DATA_ROOT/work" --threads "$(nproc)"
```

If you have the archived release note, pass it with `--release-note`.
Choose `--filter unfiltered|exact|identity50` (runner variable `UNIREF50_FILTER`,
default `exact`). Add `--exact-audit "$DATA_ROOT/exact.json"` to report
unfiltered and remaining exact overlaps without a similarity search.
Only `identity50` and the full `--audit` require MMseqs2 on PATH.
Use `--audit "$DATA_ROOT/audit.json"` to run both matchers
on one candidate set and report per-policy removal totals and remaining overlaps.
Only the selected corpus is written. Keep scratch and the report outside public
mounts. The search retains the existing 300-hit prefilter cap. Task counts
describe observed hits and can overlap. Exact matching runs independently.

The original PEER S3 bucket is unavailable. Three archived releases use mirrors
with the original MD5 pins. For solubility and binary localization, cached
original archives take precedence. Otherwise install PyArrow to read pinned
[PEER Parquet splits](https://huggingface.co/datasets/taylor-joren/peer).
The source bucket returned `NoSuchBucket` for both archives. To audit the
mirrors from the task directory, run `python3 reference/mirrors.py "$DATA_ROOT/cache"`.
The script checks pinned digests and compares sequence-label pairs including multiplicity.

- [Solubility source and target files](https://huggingface.co/datasets/hazemessam/solubility/tree/78b55bbb602d3c32dec66731342e470f9883baf1/original)
  match in order for train (62,478), validation (6,942) and test (1,999).
  Join test lines 1,048–1,049 and 1,058–1,059 (one-based) with equal labels.
  For sequences longer than 1,200 residues retain the first and last 600.
- [DeepLoc 1.0](https://services.healthtech.dtu.dk/services/DeepLoc-1.0/)
  matches the binary test in order (1,749) and pooled development as a multiset
  (6,913). Use S=1 and M=0, exclude unknowns and keep the first and last 500
  residues above length 1,000. The FASTA does not separate train from validation.

These independent checks do not establish exact PEER archive equivalence.
With trusted original `solubility.tar.gz` and `subcellular_localization_2.tar.gz`
in the cache, append `--original` to compare each ordered split against the
MD5-pinned LMDBs. Never use untrusted archives, as LMDB records use pickle.

See [split definitions](README.md) for the new tasks.

### Human PPI

Use a new data root when upgrading. Preparation replaces both public and
private views, including any previous pretraining corpus. Never mix legacy
PEER Human PPI training pairs with the HIPPIE evaluation split.

The converter downloads the [HIPPIE HC-HRNI3 archive](https://cbdm-01.zdv.uni-mainz.de/hippie/downloads/HIPPIE-HC-HRNI3.zip)
to `cache/HIPPIE-HC-HRNI3.zip`. The pinned ZIP contains CSVs only.
For train, validation and balanced test, it resolves all 12,731 accessions
against UniProtKB 2026_04, including unreviewed human entries. For offline
use or after a release change, stage `cache/hippie-uniprot-2026_04.tsv`
from that release. Each headerless LF-terminated line contains the primary
accession and uppercase sequence separated by one tab, sorted by accession.
See `hippie.py` for exact archive and mapping SHA-256 pins. The materializer
also verifies all four emitted JSONL hashes in `hippie-splits.json`.
Keep the archive and mapping private to the operator. This repository
distributes preparation code only. Check redistribution rights with the
[HIPPIE maintainers](https://cbdm-01.zdv.uni-mainz.de/hippie/) before sharing
derived data. The article license alone does not establish archive terms.

### Outputs

Both scripts are **operator-run**, never executed automatically by Harbor, and safe to
rerun. They produce:

```text
/path/to/peer-data/
  cache/                       # downloads + extracted archives (deletable)
  public/development/          # each entry mounted read-only under /workspace/data in the dev container
    manifest.json  stats.json
    fit/<task>.jsonl  tune/<task>.jsonl
    pretrain/uniref50_subset.fasta  pretrain/manifest.json
  public/verifier/             # mounted read-only at /benchmark for the verifier
    manifest.json  <task>.jsonl        # inputs only, no labels
  private/                     # mounted only into the trusted grader service
    manifest.json  <task>.jsonl        # {"example_id","label"} rows
```

`pretrain/manifest.json` records the UniRef50 release note, the source file's
size and SHA-256, whether it matched the pinned release, the sampling seed and
scan counts, how many sequences the decontamination removed, and the resulting
length distribution. A build whose `pinned_release` is null came from a
drifted source and must not be compared with the shipped references.

Split mapping: PEER `train` → `fit`, `valid` → `tune`, and the PEER-standard
test split → the held-out eval view (`test` for most tasks,
`test_fold_holdout` for `fold`, `cb513` for `secondary_structure`). The
remaining upstream splits (fold family/superfamily holdouts, SSP
casp12/ts115, PPI cross-species tests) are not materialized. Exact expected
row counts are asserted in `materialize.py`; a count or checksum mismatch
fails loudly.

`stats.json` records fit-split label means and standard deviations for regression
and class counts for classification and secondary structure. The starter and
fixed-statistic control use these statistics.

## Wiring the environments

For `runner/run.sh`, write the environment file that the prepare command would
normally create, using the same `EVAL_ROOT` as the runner:

```bash
env_dir="${ENVS_DIR:-$EVAL_ROOT/envs}"
mkdir -p "$env_dir"
printf 'TASK_DATA_DIR=%s\nTASK_PRIVATE_DIR=%s\n' "$DATA_ROOT" "$DATA_ROOT" \
  > "$env_dir/protein-sequence-modeling.env"
```

For a direct Harbor run, export the two variables consumed by the compose files:

```bash
export TASK_DATA_DIR=/path/to/peer-data       # development entries (public/development/*)
export TASK_PRIVATE_DIR=/path/to/peer-data    # verifier inputs (public/verifier) and grader labels (private)
```

The development container never sees `public/verifier` or `private`. The
verifier inference service mounts inputs only; labels are mounted solely into
the separate grader service (see [../../tests/README.md](../../tests/README.md)
for the actual isolation boundary and its limits).
