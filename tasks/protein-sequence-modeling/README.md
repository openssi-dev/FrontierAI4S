# Protein Function Prediction

A protein’s amino acid sequence can reveal how stable it is, where it goes in the cell, and what it binds. The eleven tasks cover function, localization, structure, and protein interactions. Training one model across them tests whether the tasks help or interfere with each other.

The model takes one protein sequence or, for interaction tasks, a pair. It returns class scores, numeric predictions, or three secondary-structure scores per residue, depending on the task. All eleven tasks must share learned parameters.

## Data

The revised suite uses ProteinGym, FLIP2, HIPPIE 3.0 HC-HRNI3 and seven retained PEER tasks. It provides 637,877 training and 283,526 tuning rows. The verifier holds out 1,179,756 examples. UniRef50 filtering removes exact full-sequence matches to held-out proteins by default. Related proteins can remain. See [sources, licenses and split rules](environment/data/README.md).

The repository ships preparation code, and users obtain the data from the original sources. [runner/prepare.sh](../../runner/prepare.sh) converts the source archives and builds the pretraining corpus. See the [materialization guide](environment/data/MATERIALIZE.md) for the pinned UniRef50 release and manual setup.

The [UniRef50 audit](environment/data/UNIREF_AUDIT.md) compares exact and similarity-based overlap across all eleven tasks.

## Workspace

- The [starting recipe](environment/baseline/starter/README.md) reproduces the ESM-2 8M architecture from random initialization. It pretrains on UniRef50, fine-tunes jointly on all eleven tasks, and selects a checkpoint on `tune`. The recipe budgets 11 hours of training on one GPU.
- The [reference models](environment/references/README.md) include ESM-2 configurations and measured runs. The workspace also includes the [fixed-statistic control](environment/baseline/trivial/README.md) and the [development scorer](environment/evaluation/README.md).
- The [submission contract](environment/contract.md) specifies what to put in `/workspace/submission` and how to format predictions. The reference papers are linked below.

## Evaluation

The verifier runs the frozen submission offline via `infer.sh` on held-out inputs. It runs yeast and human interaction pairs in both orientations and averages the two probabilities. A separate grader uses the private labels to score the predictions.

Each task gets a signed skill score based on balanced accuracy, three-state secondary-structure accuracy, Spearman rank correlation, or affinity root mean square error. The grader averages task skills within each of the four areas, gives the areas equal weight, and clips the final score to the range from 0 to 1.

Each Function task contributes 6.25% before clipping. ProteinGym averages within-assay Spearman by protein and then by functional category. FLIP2 weights TrpB and Hydro equally. The fixed-statistic control scored 0.000201 on the revised suite. Report raw scores until a matched reference is available. The previous 0.613 calibration and starter runs belong to the [historical protocol](https://github.com/openssi-dev/FrontierAI4S/tree/41c4de73a02692576799f0f6dca78da6ec659f2e/tasks/protein-sequence-modeling).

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

From this task directory in a full Git checkout, run `python3 reference/replay.py`. It reads the [fixture](reference/legacy.json), verifies the [original grader](https://github.com/openssi-dev/FrontierAI4S/blob/5de32a4bbb16a522bb1481f9e94aec9ac2a4d864/tasks/protein-sequence-modeling/tests/metrics.py) by SHA-256 and calls its `task_skill` and `aggregate_pillars` offline.

Spearman is already a skill. BA skill is `(BA − 1/K)/(1 − 1/K)` with K = 2 for binary tasks, 10 for subcellular localization and 136 represented folds among 1,195 labels. Q3 skill is `(Q3 − 0.4306464618)/(1 − 0.4306464618)`. Affinity skill is `1 − RMSE/3.083206134`.

Averaging signed skills within each group gives Function 0.775000, Localization 0.727056, Structure 0.503489 and Protein interactions 0.444882. Their equal-weight mean, clipped once to [0, 1] using full precision, is **0.6126067520470132**. The stored frontier is **0.6126023837200013**. Both display as **0.613**. Rounding could explain the difference of +0.000004368327, but the original unrounded inputs are unavailable.

The [leaderboard mapping](https://openssi.dev/frontier-ai4s/assets/core.js) interpolates linearly from the historical control (0.00020101677056788558) to the stored frontier and then to 1, mapping those anchors to 0, 0.5 and 1. It floors negative outputs at zero. The replay maps to **0.500005638**, and only the stored frontier maps exactly to **0.5**.

### Proposed calibration for the revised suite

The three Function replacements and HIPPIE together account for 13/48 of the score before clipping. A shared model can also change performance on retained tasks. Keep raw scoring until a full matched run exists.

1. Freeze the suite, split hashes, UniRef50 2026_04 exact-match corpus and compute budget. Record the measured control (0.00020101676306635139) and repeat it if inputs change.
2. Register single-model candidates and the selection rule before evaluation. Measure the 8M starter as a baseline. A 35M model trained from scratch with seed 0 is a candidate reference. Select the model and checkpoint on the aggregate tune score alone.
3. Evaluate the frozen winner once on all eleven held-out tasks. Publish the run ID, checkpoint digest, seed, cost, unrounded metrics, skills and pillars. Label a single-seed estimate as such. Keep specialist comparisons separate.
4. Propose the resulting raw aggregate as the new frontier only after verifying eligibility, reproducibility and a score strictly between the control and 1. Version the anchors together and reuse the mapping above upon approval. Timing trials and incomplete training runs cannot establish the frontier.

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
