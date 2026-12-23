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

## Running

Set up Docker, the runner, and agent credentials as described in the [evaluation guide](../../EVALUATING.md). Run the standard prepare command from the repository root after staging the pinned UniRef50 FASTA in the data root's cache.

```bash
export EVAL_ROOT=/path/to/frontierai4s-runs DOCKER=docker
runner/prepare.sh protein-sequence-modeling /data/protein-sequence-modeling
```

This task pins release 2026_03, which UniProt has moved to its archive. Follow the [manual preparation instructions](environment/data/MATERIALIZE.md#materialization) for that release.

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
