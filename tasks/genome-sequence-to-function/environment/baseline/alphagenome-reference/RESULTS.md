# Full-resolution AlphaGenome starter · V5

The final checkpoint covers all 41,020 FOLD_0 training windows once. Training started
from random weights (seed 42). One H200 processed 19,000 windows. Six H200s
resumed that checkpoint for the remaining 22,020 windows in 3,670 AdamW updates.
The six-GPU stage took about 2 h 3 min including checkpoint writes and validation.
Peak allocated memory on the logging rank was 63.5 GiB and 78.5 GiB, respectively.
See [training and packaging](README.md) and the [score definition](../../contract.md).

Both splits use the same final weights. Predictions were sharded across six GPUs,
merged by public manifest ID, validated and scored with the shared evaluation code.
These are raw V5 results.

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

The enhancer branch uses the signed distance-matched concordance. Global AP is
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

The single-H100 verifier runtime has not been measured for these weights.
The sparse junction output covers 14.86% of test queries. Interpret the junction
Pearson alongside this coverage and the enhancer score alongside its matched counts.
