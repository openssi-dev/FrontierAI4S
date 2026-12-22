# Baselines

Reference implementations that run in this workspace and publish a package that follows
`/workspace/contract.md`. `RESULTS.md` in each directory holds historical measurements. No weights
are shipped.

| baseline | what it is | reward |
| --- | --- | ---: |
| [`starter/`](starter/) | ESM-2 `esm2_t6_8M` from scratch: masked-language pretraining on the UniRef50 subset, joint fine-tuning on all eleven tasks, `tune` selection; 11 h on one H100 | pending |
| [`trivial/`](trivial/) | per-task constants, no training | 0.000201 |

`/workspace/references/measured_runs.md` records further measured configurations (a 37M generic
transformer, throughput per model size).
