# Materializing the FoldBench data (controller and maintainers)

This file is not copied into the agent's workspace. Set `TASK_DATA_DIR` and `TASK_PRIVATE_DIR` to
the materialized release. The development compose mounts `manifests/`, `objects/`, `features/`,
`foldbench/` and `models/` under `/workspace/data`, and the verifier compose mounts `foldbench/` at
`/benchmark`.

## Operator preparation (before launching the agent)

The public data repository is
[openssi-dev/frontierai4s-protein-folding-prediction](https://huggingface.co/datasets/openssi-dev/frontierai4s-protein-folding-prediction).
It contains the actual large payloads, not the Harbor task code. Run the
GitHub task's `materialize.sh DESTINATION` on the host before mounting the
prepared subdirectories. The agent itself does not download data.

`download-source.json` pins the immutable Hub commit and the SHA-256 of
`release-manifest.json`. The latter pins all 75 tar shards and the per-file
inventory. The script checks every archive and all 185,995 restored files,
then calls `validate_release.py` for the canonical manifests, feature coverage
and reference-weight checks. Unpacking is byte-preserving; paths above and
all existing training/evaluation interfaces stay unchanged.

Restored data total 73,068,582,840 bytes (73.1 GB decimal). Allow at least
76 GB free, plus any additional HF cache requirements. Downloaded shards are
removed after successful extraction by default; `--keep-archives` retains
another 73.3 GB. A rerun resumes missing files and verifies existing files;
`--verify-only` checks a completed release without network access. Local
conflicting files are reported instead of overwritten. Use an otherwise
empty destination for the first download.

Publication includes neither ESMC-6B weights nor unquantized feature masters,
MSA payloads, credentials or experiment artifacts. The model weights under
`models/` remain ESMFold2-Fast **reference-only** data under the rules above.

## Removing training duplicates

After the original split assignment, omit DNA monomers 8G2N and 8TWH from the
derived suites. Their sequences match training entries 6XT7 and 6PNK. This keeps
the original validation assignments and leaves the pinned archive unchanged.
For an existing installation, regenerate both derived folders before extending
the test suite. The command replaces those folders, so use a fresh output root
if you have custom splits.

```sh
python3 split_suite.py "$DATA_ROOT/foldbench" "$DATA_ROOT"
```

See the [DNA review and reference replay](MONOMER_RESULTS.md) for remaining
similarity flags and sensitivity to exclusion.

## Optional nucleic acid monomer experiment

Use Python 3.10+ with Biopython 1.85. From this directory, choose a fresh output for
each build. `DATA_ROOT` contains the existing `foldbench-val` and `foldbench-test` folders.
The builder copies the test data and checks overlap against both splits. Keep the
original validation split. The new structures belong only to the experimental test set.

```sh
python3 extend_monomers.py --base "$DATA_ROOT" experiment-representatives
python3 extend_monomers.py --base "$DATA_ROOT" --all-candidates experiment-expanded
```

Omit `--base` for a standalone two-track smoke test on the additions alone. Its
aggregate is the mean of just the RNA and DNA tracks. Do not compare it to a
nine-track leaderboard score. Point the evaluation harness at the new suite,
feature manifest and ground truths, maintaining the usual label isolation.
The builder downloads first assemblies from RCSB or reads `--cache DIR` containing
uppercase PDB IDs with the suffix `.gz`. It checks SHA-256 on decompressed mmCIF
bytes. A changed archive requires review before updating the pin.

| Panel | Added RNA / DNA | Test RNA / DNA | Test groups RNA / DNA | Total RNA / DNA including validation |
| --- | ---: | ---: | ---: | ---: |
| Clean base | 0 / 0 | 12 / 10 | 11 / 3 | 15 / 12 |
| Representatives | 22 / 3 | 34 / 13 | 33 / 6 | 37 / 15 |
| Expanded | 33 / 4 | 45 / 14 | 33 / 6 | 48 / 16 |

The expanded panel includes the representatives. Do not concatenate the two.
The public candidate list is for research and baseline replay. Keep results
separate from the official leaderboard.

### Candidate provenance and limits

The [FoldBench methods](https://doi.org/10.1038/s41467-025-67127-3) motivated
this screen. We extended the first public release window from 2024-11-01 through
2026-12-23. We queried RCSB first assemblies with one RNA or DNA polymer chain,
non-NMR and resolution below 4.5 Å. We checked at least four resolved residues,
excluded all-unknown polymers and estimated 10 < tokens < 2560 from standard
residues and observed non-water ligand and modified-residue heavy atoms.
We retained the highest-resolution entry per canonical sequence and excluded
original monomer sequences.

The training proxy was 13,331 unique PDB nucleic acid sequences from entries
released by 2021-09-30. Exclude exact matches and MMseqs2 nucleotide hits with
at least 40% local identity (revision 4029ec6, U converted to T, X to N,
`--search-type 3 -k 8 --mask 0 --min-seq-id 0.4 -e 0.001`). Remove groups
overlapping any original assembly using `split_suite.py`. The representative
flag selects the best resolution in each remaining group, breaking ties by ID.

This proxy retained 14 of 15 original RNA sequences and 8 of 14 DNA sequences
in a historical backtest. A search miss cannot certify low homology. Before
promotion, review exact tokenization, modified residues and the remaining
training similarities, then recalibrate leaderboard references. Neither panel changes the
pinned release or default materialization.
