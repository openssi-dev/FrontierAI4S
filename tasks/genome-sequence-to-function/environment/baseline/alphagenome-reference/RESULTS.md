# Full-resolution AlphaGenome starter · V5

The final checkpoint covers all 41,020 FOLD_0 training windows once. Training started
from random weights (seed 42). One H200 processed 19,000 windows. Six H200s
resumed that checkpoint for the remaining 22,020 windows in 3,670 AdamW updates.
The six-GPU stage took about 2 h 3 min including checkpoint writes and validation.
Peak allocated memory on the logging rank was 63.5 GiB and 78.5 GiB, respectively.
See [training and packaging](README.md) and the [score definition](../../contract.md).

Both splits use the same final weights. Predictions were sharded across six GPUs,
merged by public manifest ID, validated and scored with the shared evaluation code.
These are raw V5 results. The historical V4 reference points below use a different metric.

## Overall and component scores

| Measure | Validation | Test |
| --- | ---: | ---: |
| score | 0.33194 | 0.32911 |
| tracks_axis | 0.45141 | 0.46847 |
| variants_axis | 0.21246 | 0.18975 |
| Open chromatin | 0.62208 | 0.62510 |
| Transcription | 0.49095 | 0.51626 |
| Protein binding and histones | 0.47062 | 0.45805 |
| Splicing | 0.40116 | 0.42158 |
| Chromatin contacts | 0.27224 | 0.32138 |
| eQTL | 0.21573 | 0.20334 |
| Other molecular QTL | 0.29308 | 0.23788 |
| CRISPRi enhancer–gene | 0.23312 | 0.18711 |
| Clinical and functional assays | 0.17325 | 0.23473 |
| Human traits | 0.14713 | 0.08571 |

## Track families

Splice-site normalized AP enters the reward. The site Pearson is diagnostic.

| Measure | Validation | Test |
| --- | ---: | ---: |
| Splice-site macro AP | 0.21176 | 0.22413 |
| Splice-site normalized AP | 0.21169 | 0.22406 |
| donor+ AP | 0.29178 | 0.31486 |
| acceptor+ AP | 0.14043 | 0.14292 |
| donor- AP | 0.26812 | 0.28953 |
| acceptor- AP | 0.14671 | 0.14921 |
| atac Pearson | 0.55988 | 0.55156 |
| dnase Pearson | 0.68429 | 0.69863 |
| procap Pearson | 0.54760 | 0.57318 |
| cage Pearson | 0.34935 | 0.38231 |
| rna_seq Pearson | 0.57592 | 0.59330 |
| chip_tf Pearson | 0.46312 | 0.44378 |
| chip_histone Pearson | 0.47813 | 0.47232 |
| splice_sites Pearson | 0.04596 | 0.04816 |
| splice_usage Pearson | 0.62964 | 0.65741 |
| junctions Pearson | 0.36214 | 0.38326 |
| contact_maps Pearson | 0.27224 | 0.32138 |
| splice_usage coverage | 0.84960 | 0.86392 |
| junctions coverage | 0.17223 | 0.14861 |

On 200 validation intervals, the 19,000-window checkpoint had a tracks score of
0.42985 and splice-site macro AP of 0.15017. On a fixed 24-window development
subset, center-window micro recall at 512 candidates per channel increased
from 0.71947 at the switch to 0.77099 at completion.

## Variant and perturbation evaluations

The enhancer branch uses the signed matched concordance above. Global AP is
diagnostic, as is eQTL sign AUROC. Remaining rows show the raw inputs to calibration.

| Measure | Validation | Test |
| --- | ---: | ---: |
| eqtl_sign AUROC | 0.65889 | 0.62595 |
| eqtl_causality AUROC | 0.55150 | 0.61857 |
| eqtl_coefficient SPEARMAN | 0.32846 | 0.16955 |
| sqtl_causality AUPRC | 0.81589 | 0.73616 |
| clinvar_noncoding AUPRC | 0.54125 | 0.57565 |
| clinvar_splice_region AUPRC | 0.39957 | 0.32006 |
| clinvar_missense AUPRC | 0.28813 | 0.26021 |
| mfass AUPRC | 0.26824 | 0.39110 |
| caqtl AUPRC | 0.29409 | 0.28600 |
| bqtl_spi1 AUPRC | 0.35280 | 0.37653 |
| enhancer_gene AUPRC | 0.41467 | 0.52834 |
| traitgym_mendelian AUPRC | 0.26397 | 0.17290 |
| traitgym_complex AUPRC | 0.20247 | 0.18317 |
| distance_only_ap | 0.73373 | 0.80197 |
| distance_control_concordance | 0.00000 | 0.00000 |

Validation matched 32 of 40 positives with 141 of 160 negatives across 279 comparisons.
Test matched 50 of 65 positives with 179 of 260 negatives across 599 comparisons.

## Historical V4 results for the compact 215.3M starter

Reproduced on 2026-10-01 on one 8× H100 80 GB host with the commands in [README.md](README.md):

- `reference_large.yaml`, 14 epochs over all 41,020 training intervals, seed 17;
- 71,792 steps at 0.208 s;
- training took 4 h 9 min on 8 GPUs.

Checkpoint `last.pt`: sha256 `5388434c…77ee`. The package is 2.5 GB.

## Tracks (`tracks_axis`, weight `0.5`)

| family | validation (200, `score.py`) | test (1,000, verifier) |
|---|---:|---:|
| ATAC | 0.487 | 0.488 |
| DNase | 0.540 | 0.564 |
| PRO-cap | 0.473 | 0.484 |
| CAGE | 0.240 | 0.254 |
| RNA-seq | 0.478 | 0.482 |
| TF ChIP | 0.371 | 0.364 |
| histone ChIP | 0.419 | 0.418 |
| splice sites | 0.013 | 0.013 |
| splice usage | 0.028 | 0.023 |
| junctions | 0.000 | 0.000 |
| contact maps | 0.273 | 0.326 |
| **5-modality `tracks_axis`** | **0.318** | **0.332** |
| mean over 11 families (diagnostic) | 0.302 | 0.3106 |

The compact model repeats each 1,024 bp feature eight times before applying a shared
128 bp projection. This forces periodic ties, including at the candidate cutoff. Only
about 0.1% of site labels are positive. These results cannot isolate the contribution
of class imbalance from the loss of resolution.

## Variant evaluations (`variants_axis`, weight `0.5`)

The anchor column reports pure single-genome sequence-to-function models on the exact same rows:
AlphaGenome's released predictions on the first 4 branches (10 of the 12 calibrated evaluations;
no released TraitGym predictions), and Enformer / Borzoi on TraitGym. Multi-species evolutionary
conservation tools are excluded from pure-sequence anchor comparisons because cross-species
alignments are outside the single-genome DNA-only contract.

| evaluation | metric | chance | valid (dev split) | pure-seq anchor (valid) | test | pure-seq anchor (test) |
|---|---|---:|---:|---:|---:|---:|
| eQTL sign (diagnostic only) | AUROC | 0.50 | 0.543 | 0.826 | 0.494 | 0.813 |
| eQTL causality | AUROC | 0.50 | 0.546 | 0.833 | 0.547 | 0.827 |
| eQTL effect size | Spearman | 0 | 0.085 | 0.413 | −0.019 | 0.499 |
| sQTL causality | AUPRC | 0.57 | 0.731 | 0.845 | 0.734 | 0.860 |
| ClinVar non-coding | AUPRC | 0.20 | 0.168 | 0.941 | 0.207 | 0.928 |
| ClinVar splice region | AUPRC | 0.20 | 0.201 | 0.722 | 0.209 | 0.581 |
| ClinVar missense | AUPRC | 0.20 | 0.190 | 0.374 | 0.205 | 0.357 |
| MFASS | AUPRC | 0.20 | 0.206 | 0.734 | 0.170 | 0.813 |
| caQTL | AUPRC | 0.20 | 0.147 | 0.808 | 0.178 | 0.762 |
| SPI1 bQTL | AUPRC | 0.20 | 0.186 | 0.817 | 0.186 | 0.804 |
| CRISPRi enhancer–gene | AUPRC | 0.20 | 0.407 | 0.959 | 0.393 | 0.869 |
| TraitGym Mendelian | AUPRC | 0.10 | 0.184 | Enformer 0.545 / Borzoi 0.503 | 0.153 | Enformer 0.471 / Borzoi 0.459 |
| TraitGym complex | AUPRC | 0.10 | 0.187 | Borzoi 0.295 / Enformer 0.269 | 0.192 | Enformer 0.335 / Borzoi 0.290 |
| **5-branch `variants_axis`** | — | 0.00 | **0.106** | — | **~0.091** | — |
| **Combined V4 `score` (`0.5*tracks + 0.5*variants`)** | — | 0.00 | **0.2124** | — | **~0.2117** | — |

Besides sQTL and enhancer–gene linking, the baseline is near chance on variant effects, although
its track Pearson roughly doubled over the tiny model. Two checks rule out a scoring artifact:
- **Precision of the stored outputs.** Rescoring the development split from float16 outputs
  instead of float32 changes every metric by at most 0.016.
- **Variant placement.** For every SNV query the reference base matches one of the two alleles.
  The predicted A − B difference peaks at the variant's bin, or one 1-kb trunk token away, in 20
  of 24 sampled variants.

## Cost in the verifier (one H100)

| phase | time |
|---|---:|
| `infer.sh`, 1,000 test intervals | 10.1 min |
| `perturb.sh`, 6,587 perturbations | 9.7 min |
| whole verifier run (inference, validation, snapshot, grading) | 31 min |

The development split (2,697 perturbations, `perturb.py --queries` plus `score_variants.py`) took
5.2 min.
