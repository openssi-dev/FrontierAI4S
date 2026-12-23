# Protein sequence data

Schema `peer-protein-input/v2`. Row and prediction formats are specified in
`/workspace/contract.md`. In this workspace, `/workspace/data` holds this file and four read-only
mounts:

```text
/workspace/data/manifest.json, stats.json       split manifest; fit-split label statistics
/workspace/data/fit/<task>.jsonl                 labeled training rows
/workspace/data/tune/<task>.jsonl                labeled rows for model selection
/workspace/data/pretrain/uniref50_subset.fasta   unlabeled UniRef50, operator-selected policy
/workspace/data/pretrain/manifest.json           how the corpus was built
```

The held-out test inputs and labels are not in this workspace.

## Sources

The [ProteinGym v1.3 substitutions](https://github.com/OATML-Markslab/ProteinGym) release
uses the project's MIT license. Credit Notin et al. (2023) and the original studies
in the pinned inventory. [FLIP2](https://flip.protein.properties/) distributes
TrpB (Johnston et al.) and Hydro (Escobedo et al.) under CC BY 4.0.
Human PPI uses [HIPPIE 3.0 HC-HRNI3](https://cbdm-01.zdv.uni-mainz.de/hippie/download/)
and [UniProtKB](https://www.uniprot.org/help/license) human sequences (2026_04,
CC BY 4.0 for UniProt data). See [HIPPIE 3.0](https://doi.org/10.1093/nar/gkag1183)
for dataset construction. The other seven tasks retain the [PEER](https://arxiv.org/abs/2206.02096)
and [TAPE](https://arxiv.org/abs/1906.08230) source terms and splits.
The operator pins source digests in `fitness.py`, `hippie.py` and `materialize.py` and checks
the generated fitness and Human PPI views against split fingerprints.

## Split membership

- Hash the original ProteinGym UniProt ID with SHA-256, interpret as a big-endian
  integer and take modulo five. Use the GFP_AEQVI key for Q8WTC7_9CNID and
  NCAP_I34A1 for I6TAH8_I68A0 to keep related scaffolds together.
  Buckets 0, 2 and 1 provide disjoint zero-shot fit, tune and evaluation proteins,
  respectively. Retain all substitution variants for those proteins.
- Buckets 3 and 4 supply supervised single substitutions. For one-based position
  p, p modulo five selects evaluation (0), tuning (1) or training (2–4).
  Multiple substitutions are excluded from this task. All assays for a protein
  follow the same rule. The evaluation has 40 zero-shot and 99 supervised assays.
- Use the published TrpB two-to-many and Hydro three-to-many files. Training
  rows marked validation go to tune. Official test rows have more than two and
  three mutations respectively. The four FLIP2 backgrounds are separate from
  the zero-shot panel. The converter rejects cross-view duplicate fitness
  sequences, shared wild types across partitions and development variants
  equal to a held-out zero-shot wild type.
- Higher scores predict higher DMS_score or FLIP2 target. ProteinGym uses signed Spearman within each assay. Average assays per protein
  within each functional category, then average proteins within category and
  give the five categories equal weight. FLIP2 averages two signed Spearman
  correlations, one for TrpB and one for Hydro. Ties use average ranks. A
  constant vector or a group with fewer than two variants contributes zero.

- Human PPI uses the published training, validation and balanced test sets.
  Group pairs by unordered full sequences, drop conflicting groups and keep
  one example per consistent group. Reject any identical sequence across
  Human PPI splits. Other tasks can include individual proteins. Hash the
  split and canonical pair to choose an input order, assign IDs and sort
  rows independently of source order. Only the two sequences are features.
  The 1:10 test variant stays outside all three data views.

| Task | fit | tune | eval | eval split |
| --- | --- | --- | --- | --- |
| proteingym_zero_shot | 146,823 | 176,969 | 841,920 | unseen proteins |
| proteingym_supervised | 205,258 | 68,818 | 68,120 | position modulo 5 = 0 |
| flip2 | 9,793 | 2,448 | 240,992 | TrpB and Hydro test |
| solubility | 62,478 | 6,942 | 1,999 | test |
| subcellular_localization | 8,420 | 2,811 | 2,773 | test |
| binary_localization | 5,184 | 1,729 | 1,749 | test |
| fold | 12,312 | 736 | 718 | test_fold_holdout |
| secondary_structure | 8,678 | 2,170 | 513 | cb513 |
| yeast_ppi | 4,945 | 95 | 394 | test |
| human_ppi | 171,565 | 20,605 | 20,252 | HC-HRNI3 balanced test |
| ppi_affinity | 2,421 | 203 | 326 | test |
| **total examples** | **637,877** | **283,526** | **1,179,756** | |

## Pretraining corpus

The labeled pool is small next to what a protein language model needs, so the
task also ships **unlabeled UniRef50**, built by the task's
`build_pretrain_subset.py`. Source:
`https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.fasta.gz`
(CC BY 4.0). That URL always serves the *current* UniRef release, which UniProt
replaces every eight weeks, so the builder pins **release 2026_03
(02-Sep-2026): 8,780,552,383 bytes, SHA-256
`95bdf597d2f892295b5aa2925f5da593e1f2e1fcd7a0a4f5e66b9f1c2e83290d`,
38,840,027 clusters, 37,384,515 within 30–1024 residues** and refuses to build
from anything else unless `--allow-drift` is passed. Once 2026_03 leaves the
current slot it is only available inside
`previous_releases/release-2026_03/uniref/uniref2026_03.tar.gz`. The builder uses all in-range sequences with `--all` or a seeded reservoir
sample across the whole length-sorted input. The default `exact` removes full-length sequence
matches. Related proteins can remain. Optional `identity50` removes MMseqs2
hits with at least 50% identity and 80% coverage of both sequences.
`unfiltered` keeps all candidates.
The pretraining manifest records the chosen policy. The filter compares
against evaluation variants and both chains of each pair.

**Batch by tokens, not by sequences.** Over this length distribution (mean 265,
p99 1659) fixed 64-sequence batches pad to the batch maximum and waste **3.4× of
the compute** — real tokens are only 29.3% of what is processed. Sorting by
length before forming token-budget batches removes essentially all of it
(99.9% efficiency) and measures 4× faster end to end. ESM-2 batches this way
too ("2 million tokens as batch size"); a candidate that uses fixed-count
batches is giving up most of its budget.
