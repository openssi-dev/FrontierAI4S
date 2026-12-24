# Protein Function Prediction

A protein’s amino acid sequence can reveal how stable it is, where it goes in the cell, and what it binds. The eleven tasks cover function, localization, structure, and protein interactions. Training one model across them tests whether the tasks help or interfere with each other.

The model takes one protein sequence or, for interaction tasks, a pair. It returns class scores, numeric predictions, or three secondary-structure scores per residue, depending on the task. All eleven tasks must share learned parameters.

## Data

The revised suite uses ProteinGym, FLIP2, HIPPIE 3.0 HC-HRNI3 and seven retained PEER tasks. It provides 637,877 training and 283,526 tuning rows. The verifier holds out 1,179,756 examples. UniRef50 filtering removes exact full-sequence matches to held-out proteins by default. Related proteins can remain. See [sources, licenses and split rules](environment/data/README.md).

The [public FLIP2 development subset](https://huggingface.co/datasets/openssi-dev/frontierai4s-protein-sequence-modeling/tree/21b308636b7d574b4ae1e4bcc43bc13f6022be83) contains 9,793 fit and 2,448 tune rows. It covers one task and excludes all verifier data.

The repository ships preparation code, and users obtain the data from the original sources. [runner/prepare.sh](../../runner/prepare.sh) converts the source archives and builds the pretraining corpus. See the [materialization guide](environment/data/MATERIALIZE.md) for the pinned UniRef50 release and manual setup.

The [UniRef50 audit](environment/data/UNIREF_AUDIT.md) compares exact and similarity-based overlap across all eleven tasks.

## Workspace

- The [official baseline](#official-baseline) is pretrained ESM-2 35M fine-tuned on all eleven tasks. Its raw test score is **0.32697709** at step 8,000 (seed 0). The [starter](environment/baseline/starter/README.md) is optional example code for participants.
- The [reference models](environment/references/README.md) include ESM-2 configurations and measured runs. The workspace also includes the [fixed-statistic control](environment/baseline/trivial/README.md) and the [development scorer](environment/evaluation/README.md).
- The [submission contract](environment/contract.md) specifies what to put in `/workspace/submission` and how to format predictions. The reference papers are linked below.

## Evaluation

The verifier runs the frozen submission offline via `infer.sh` on held-out inputs. It runs yeast and human interaction pairs in both orientations and averages the two probabilities. A separate grader uses the private labels to score the predictions.

Each task gets a signed skill score based on balanced accuracy, three-state secondary-structure accuracy, Spearman rank correlation, or affinity root mean square error. The grader averages task skills within each of the four areas, gives the areas equal weight, and clips the final score to the range from 0 to 1.

Each Function task contributes 6.25% before clipping. ProteinGym averages within-assay Spearman by protein and then by functional category. FLIP2 weights TrpB and Hydro equally. The fixed-statistic control scored 0.000201 on the revised suite. Report raw scores until a matched reference is available. The previous 0.613 calibration and starter runs belong to the [historical protocol](https://github.com/openssi-dev/FrontierAI4S/tree/41c4de73a02692576799f0f6dca78da6ec659f2e/tasks/protein-sequence-modeling).

### Official baseline

The official baseline is the step-8,000 checkpoint. Step 3,000 is included to show the effect of 5,000 additional updates. Both runs use the [official ESM-2 35M weights](https://huggingface.co/biohub/esm2_t12_35M_UR50D/tree/6fbf070e65b0b7291e7bbcd451118c216cff79d8) on the [revised suite](https://github.com/openssi-dev/FrontierAI4S/tree/45d5c0c6855586c16da21366561568f5a9bf2a03/tasks/protein-sequence-modeling).
The baseline is a benchmark reference outside the participant leaderboard. Ranked submissions must still train from scratch. Exposure to test sequences during external pretraining is unknown.
The experiments used a custom trainable encoder adapter and fresh task heads, seed 0, three RTX A6000 GPUs, PyTorch 2.6.0 and 8 examples per GPU per update. Full tuning scores selected the exports.

| Run ID | Selected step | Tune | Raw test | Train including validation (GPU-h) | Replay (GPU-h) |
|---|---:|---:|---:|---:|---:|
| official-esm2-35m-finetune-seed0-20261223T174120Z | 3,000 | 0.33004149 | 0.30408525 | 3.6658 | 2.2746 |
| official-esm2-35m-continue-5000-seed0-20261223T200518Z | 8,000 | 0.36523541 | 0.32697709 | 3.3675 | 2.2836 |

The first run completed 3,739 updates with peak encoder/head rates of 2e-5/1e-4. Validation consumed part of the wall-clock decay schedule.
The continuation loaded all step-3,000 weights with fresh AdamW state. Rates rose to 5e-6/2.5e-5 over 100 updates and decayed by cosine to 10% over 4,900 more updates. Validation consumed no schedule steps. Tune scores at steps 5,000 and 7,000 were 0.354004 and 0.360882.

| Task | Metric | Step 3,000 | Step 8,000 |
|---|---|---:|---:|
| ProteinGym zero-shot | Spearman | 0.17852314 | 0.19382103 |
| ProteinGym supervised | Spearman | 0.20183269 | 0.24928131 |
| FLIP2 | Spearman | 0.23806682 | 0.15216453 |
| Solubility | BA | 0.69641141 | 0.71289940 |
| Subcellular localization | BA | 0.46893260 | 0.54221714 |
| Binary localization | BA | 0.89676611 | 0.90735734 |
| Fold | BA | 0.03210650 | 0.04198718 |
| Secondary structure | Masked accuracy | 0.79279311 | 0.79501043 |
| Yeast PPI | Two-order BA | 0.56948144 | 0.60927195 |
| Human PPI | Two-order BA | 0.52234118 | 0.51036775 |
| PPI affinity | RMSE (lower is better) | 3.35991567 | 3.24578846 |

Both native replays covered 1,179,756 examples plus reversed PPI inputs and used the prediction-only grader after sealing. These measurements exclude Harbor orchestration. Combined cost was 11.5915 allocated GPU-hours, excluding an abandoned 3.99 GPU-hour pretraining experiment. Nine metrics improved. FLIP2 and Human PPI declined. The earlier test result was available before continuation, so this comparison is exploratory.

Exported model SHA-256 digests in step order

- 3,000 — `0b7bae8bd400103a7821d463a80d7f43e018ccc382ec744a52de698964393141`
- 8,000 — `cb8149e593b410cdc4c736e043059f86c0985334b01456864007101321f33774`

### Historical reference audit

The [original description](https://github.com/openssi-dev/FrontierAI4S/blob/5de32a4bbb16a522bb1481f9e94aec9ac2a4d864/tasks/protein-sequence-modeling/README.md#evaluation) selected the strongest specialist per task subject to matching the test set and metric. The [leaderboard snapshot](https://openssi.dev/frontier-ai4s/data/ssi.js) gives the values, but no per-row attribution, selection log, checkpoints or rerun IDs. This portfolio does not demonstrate performance by one shared model.

The table uses the historical verifier splits and public diagnostic values. **Reported** means a paper prints the same number. **Converted** means the displayed statistics yield it. Both identify candidate sources only. No row has a verified rerun on the distributed files. BA is balanced accuracy, the mean recall over represented classes.

| Task | Split (examples) | Metric | Raw | Skill | Evidence and candidate source |
|---|---|---|---:|---:|---|
| Fluorescence | test (27,217) | Spearman | 0.698 | 0.698000 | Unknown. [RankFlow][rank] Table 1 gives 0.687 and [Prot42][prot] Table 3 gives 0.685. |
| Stability | test (12,851) | Spearman | 0.860 | 0.860000 | Reported. [LoMuS](https://doi.org/10.1093/bioinformatics/btag509) Fig. 4A, full model with `esm2_t33_650M_UR50D`, features and LoRA. TAPE test size agrees. |
| Beta-lactamase | test (520) | Spearman | 0.912 | 0.912000 | Reported. [RankFlow][rank] Table 1, ESM-2 and ESM-IF with structural input. Random split counts agree, membership unverified. |
| Solubility | test (1,999) | BA | 0.815 | 0.630000 | Converted. [MiLaSol](https://doi.org/10.1093/bioadv/vbag233) Table 2, DeepSol. Mean of 0.80 and 0.83 class recalls. Accuracy is 0.8151. Split identity unverified. |
| Subcellular localization | test (2,773) | BA | 0.659 | 0.621111 | Converted. [Light Attention](https://pmc.ncbi.nlm.nih.gov/articles/PMC9710637/#vbab035-F3) Fig. 3, LA (ProtT5). Mean diagonal in percent (90, 81, 95, 88, 81, 70, 92, 33, 12, 17). **setDeepLoc has 2,768 examples.** |
| Binary localization | test (1,749) | BA | 0.9165 | 0.833000 | Converted. [DeepLoc](https://doi.org/10.1093/bioinformatics/btx431) Table 6, membrane classifier. (968/1006 + 647/743)/2 rounded to four decimals. Class counts agree. |
| Fold | test_fold_holdout (718) | BA | 0.1956 | 0.189641 | Unknown. [Prot42][prot] Table 3 and [HyPLM][hy] Table 4 give accuracy. BA requires class recalls. |
| Secondary structure | cb513 (513) | Masked Q3 accuracy | 0.896 | 0.817337 | Reported. [HyPLM][hy] Tables 4 and 7, ESM3-open frozen probe on CB513. Mask equivalence unverified. |
| Yeast PPI | test (394) | BA | 0.6333 | 0.266600 | Unknown. [BioMatrix][bio] Table 28 gives 4B accuracy of 62.18%. |
| Human PPI | PEER test (237) | BA | 0.8149 | 0.629800 | Unknown. [BioMatrix][bio] Table 28 gives 4B accuracy of 83.12%. [HyPLM][hy] uses 180 test pairs. |
| PPI affinity | test (326) | RMSE | 1.732 | 0.438247 | Reported. [PEER](https://arxiv.org/abs/2206.02096v2) Table 4, CNN + Contact multi-task mean (SD 0.044). Pair membership unverified. |

[rank]: https://proceedings.iclr.cc/paper_files/paper/2026/file/c9ef471a579197c4ed99df2aa542ce97-Paper-Conference.pdf
[prot]: https://arxiv.org/abs/2504.04453v2
[hy]: https://arxiv.org/abs/2611.12000v1
[bio]: https://arxiv.org/abs/2606.22138v1

The public snapshot is the only verified source for the four unattributed values. Rounded BA cannot identify a unique model or even a unique confusion matrix. On the historical splits, five integer (true negative, true positive) pairs reproduce yeast BA 0.6333 with 185 negatives and 209 positives. Three reproduce human BA 0.8149 with 119 negatives and 118 positives. This counts all integer pairs within the respective class totals whose mean class recall rounds to the published value at four decimals. Recovering the model names requires the original selection records or equivalent artifacts.

From this task directory in a full Git checkout, run `python3 reference/replay.py`. It reads the [fixture](reference/legacy.json), verifies the [original grader](https://github.com/openssi-dev/FrontierAI4S/blob/5de32a4bbb16a522bb1481f9e94aec9ac2a4d864/tasks/protein-sequence-modeling/tests/metrics.py) by SHA-256 and calls its `task_skill` and `aggregate_pillars` offline.

Spearman is already a skill. BA skill is `(BA − 1/K)/(1 − 1/K)` with K = 2 for binary tasks, 10 for subcellular localization and 136 represented folds among 1,195 labels. Q3 skill is `(Q3 − 0.4306464618)/(1 − 0.4306464618)`. Affinity skill is `1 − RMSE/3.083206134`.

Averaging signed skills within each group gives Function 0.775000, Localization 0.727056, Structure 0.503489 and Protein interactions 0.444882. Their equal-weight mean, clipped once to [0, 1] using full precision, is **0.6126067520470132**. The stored frontier is **0.6126023837200013**. Both display as **0.613**. Rounding could explain the difference of +0.000004368327, but the original unrounded inputs are unavailable.

The [leaderboard mapping](https://openssi.dev/frontier-ai4s/assets/core.js) interpolates linearly from the historical control (0.00020101677056788558) to the stored frontier and then to 1, mapping those anchors to 0, 0.5 and 1. It floors negative outputs at zero. The replay maps to **0.500005638**, and only the stored frontier maps exactly to **0.5**.

### Revised specialist frontier

**Provisional frontier estimate 0.516729.** Follow the original definition and select the strongest documented specialist per task on the same test split and metric. Keep one model variant across the components of each task. The external portfolio is separate from the single-model starter baseline. Neither an 8M nor a 35M starter run automatically sets the frontier. Keep reporting raw scores.

These are the best candidates identified in the audited tables or provisional historical values where a replacement could not be verified. The [historical audit](#historical-reference-audit) above gives individual paper links and conversions for the seven retained tasks. The [PEER leaderboards](https://torchprotein.ai/benchmark) use accuracy for several tasks where the verifier requires BA.

| Task | Metric | Candidate | Evidence and limitations |
|---|---|---:|---|
| ProteinGym zero-shot | Spearman | 0.494276 | AIDO Protein-RAG (16B), highest of 96 complete columns in the [published table][zs]. Reaggregated rounded assay results over the 40 held-out assays. External training overlap remains unverified. |
| ProteinGym supervised | Spearman | 0.629 | **Proxy only.** Kermut leads 11 complete [public prediction][pred] columns on 68,120 matched rows. Official out-of-fold predictions combine different test folds in 33 of 99 assays. |
| FLIP2 | Spearman | 0.512500 | [Tables A8 and A10][flip], CARP-640M supervised, mean of 0.509 on TrpB two-to-many and 0.516 on Hydro three-to-many. The 0.604 Hydro result uses a different initialization. |
| Solubility | BA | 0.815 | MiLaSol class recalls, rounded, test membership unconfirmed. |
| Subcellular localization | BA | 0.659 | Light Attention (ProtT5), **proxy only**. Published test size differs by five. |
| Binary localization | BA | 0.9165 | DeepLoc membrane classifier, reconstructed from class counts. |
| Fold | BA | 0.1956 | Historical diagnostic only. Missing specialist attribution and per-class recalls on 136 supported labels. |
| Secondary structure | Masked Q3 accuracy | 0.896 | ESM3-open frozen probe, CB513 mask equivalence unconfirmed. |
| Yeast PPI | BA | 0.6333 | Historical diagnostic only. Missing attribution and evidence of symmetric scoring on 394 pairs. |
| Human PPI | BA | 0.552467 | Frozen ESM-2 650M with centered cosine on 20,252 [HIPPIE][hip] pairs. See the checkpoint audit below. |
| PPI affinity | RMSE | 1.732 | PEER CNN + Contact multi-task mean, pair membership unconfirmed. |

[zs]: https://github.com/OATML-Markslab/ProteinGym/blob/144fe22b07dfaeec2b366f2346203a9838a55b4c/benchmarks/DMS_zero_shot/substitutions/Spearman/DMS_substitutions_Spearman_DMS_level.csv
[pred]: https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_supervised_substitutions_scores.zip
[flip]: https://flip.protein.properties/assets/FLIP_manuscipt.pdf
[hip]: https://cbdm-01.zdv.uni-mainz.de/hippie/download/

#### HIPPIE checkpoint audit

No public predictions matching the [HIPPIE HC-HRNI3][hip] verifier split were identified. Two supervised checkpoints were excluded before inference. Comparing unordered pairs by full sequence against the 20,252 test inputs found the following exact matches.

| Checkpoint | Training | Validation selection | Calibration | Union |
|---|---:|---:|---:|---:|
| [LoGoPPI Cross-species](https://huggingface.co/netbiolab/LoGoPPI-Cross-species/tree/6d616a76c4a87118d98220eef833fefcca54456a/data) | 661 | 45 | 18 | 724 |
| [LoGoPPI Bernett](https://huggingface.co/netbiolab/LoGoPPI-Bernett/tree/f51834bf3a3ee96988644407b0ad57ec49e7251c/data/bernett) | 2,217 | 35 | 35 | 2,287 |

Run `python3 reference/hippie_overlap.py "$DATA/public/verifier/human_ppi.jsonl" "$SOURCE"` with the linked FASTA and CSV directory. Append `--bernett` for the second checkpoint. This check uses no test labels.

The fallback uses [ESM-2 650M](https://huggingface.co/facebook/esm2_t33_650M_UR50D/tree/08e4846e537177426273712802403f7ba8261b6c) with frozen weights. This external comparison is outside the starter's from-scratch submission contract. It establishes a reproducible candidate on the full split. Stronger specialists may exist. Unlabeled pretraining exposure remains possible.

1. Verify split and weight hashes. The fit, tune and test sets have disjoint full sequences (8,952, 1,980 and 1,780 unique sequences). Keep up to 1,022 residues from the start, plus two special tokens. This truncates 278 distinct test proteins.
2. Mean-pool final residue embeddings, subtract the mean over unique fit proteins and normalize to unit length. Compare within-pair cosine with nearest-neighbor votes over labeled fit pairs (16, 128 or 1,024 neighbors). Rank neighbors by the larger sum of endpoint cosine similarities over the two alignments.
3. Select the rule and threshold by tune BA alone. Evaluate both test orientations with the frozen rule. Read test labels only after producing both prediction sets. The verifier averages their class probabilities and computes BA. No parameter updates are performed.

Run `python3 reference/hippie_replay.py "$DATA" "$CHECKPOINT"` from this task directory with the materialized data root and local checkpoint snapshot. The audit used Python 3.11, PyTorch 2.6.0, Transformers 4.48.3, BF16 inference and one RTX A6000. Run reference audits outside the participant workspace.

The centered cosine rule won on tune (BA 0.578635, threshold 0.5065442025661469). Neighbor votes at k = 16, 128 and 1,024 scored 0.559855, 0.576498 and 0.563232 respectively. Both test orientations produced identical predictions. The held-out result was **BA 0.5524666133719993** and skill **0.10493322674399863**. Specificity was 85.97% and sensitivity was 24.52%.

| Actual class | Predicted negative | Predicted positive |
|---|---:|---:|
| Negative | 8,720 | 1,423 |
| Positive | 7,630 | 2,479 |

#### Provisional aggregate

Use **0.629** for supervised ProteinGym (Kermut proxy rounded from 0.6288834544969631), the measured HIPPIE BA above, the two other new Function candidates and the seven retained values. The grader's signed skills yield Function 0.566444, Localization 0.727056, Structure 0.503489 and Protein interactions 0.269927. The full-precision equal-weight mean is **0.5167288478654234**.

For an offline sensitivity check, run `python3 reference/portfolio.py --preview 0.32697709108030765`. Applying the leaderboard interpolation with the **provisional** estimate gives 0.316320. This preview has no effect on rewards, ranking or submission eligibility.

Keep raw scoring. Before enabling normalization, verify or replace the supervised proxy and historical inputs on matching splits, and compare eligible HIPPIE specialists against this frozen checkpoint result. The measured control remains 0.00020101676306635139.

#### Reproduce the audit

Run `python3 reference/portfolio.py` for the offline calculation from the confusion matrix and task metrics. The script leaves the grader's official score unset because the historical yeast PPI row lacks evidence of symmetric scoring.

To independently check both ProteinGym rows, use Python 3.11+ and place these unmodified files under a separate audit directory outside the submission workspace. The archives include benchmark labels and external model predictions.

- [Inventory](https://github.com/OATML-Markslab/ProteinGym/blob/144fe22b07dfaeec2b366f2346203a9838a55b4c/reference_files/DMS_substitutions.csv) and [zero-shot CSV][zs] at the pinned revision
- [Substitution data](https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip), [single-substitution folds](https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/cv_folds_singles_substitutions.zip) and [supervised scores][pred] from ProteinGym v1.3

Run `python3 reference/panels.py "$AUDIT_DIR"`. It checks file hashes, applies the [task partitions](environment/data/README.md#split-membership), and uses the pinned original targets for supervised Spearman. The resulting sorted IDs and labels match the private split fingerprint. The [official fold assignments](https://github.com/OATML-Markslab/ProteinGym/blob/144fe22b07dfaeec2b366f2346203a9838a55b4c/README.md) explain why matching those rows alone cannot establish train/test isolation. The script averages assays per protein within category, then proteins within category, then all five categories. It selects one complete model column per task.

## Running

Set up Docker, the runner, and agent credentials as described in the [evaluation guide](../../EVALUATING.md). Run the standard prepare command from the repository root after staging the pinned UniRef50 FASTA in the data root's cache.

```bash
export EVAL_ROOT=/path/to/frontierai4s-runs DOCKER=docker
runner/prepare.sh protein-sequence-modeling /data/protein-sequence-modeling
```

This task pins UniRef50 release 2026_04. Follow the [manual preparation instructions](environment/data/MATERIALIZE.md#materialization) for that release.

Once preparation is complete, run an agent.

```bash
export MOUNT_ROOTS="${MOUNT_ROOTS:-} /data"
AGENT_KIND=codex HOURS=48 GRACE_SECONDS=300 GPUS=1 runner/run.sh protein-sequence-modeling
```

## Limitations

This task uses the distributed PEER splits and its own aggregate score. Direct comparisons with the PEER paper require rescoring on the same splits and metric.

## Citation and licenses

Cite Xu et al. (NeurIPS 2022 Datasets and Benchmarks) for the benchmark and Rao et al. (NeurIPS 2019) for the TAPE secondary structure and remote homology data. See the [PEER paper](https://arxiv.org/abs/2206.02096), the [TAPE paper](https://arxiv.org/abs/1906.08230), and the [upstream dataset credits and license notes](environment/data/README.md#sources).

The starter architecture follows Lin et al. (Science 2023). [ESM-2 paper](https://www.science.org/doi/abs/10.1126/science.ade2574).
