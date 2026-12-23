# Baselines

Reference implementations that run in this workspace and publish a package that follows
`/workspace/contract.md`. `RESULTS.md` in each directory holds historical measurements. No weights
are shipped.

| baseline | what it is | reward |
| --- | --- | ---: |
| [`starter/`](starter/) | ESM-2 35M selected for the revised baseline, one seed (0). The current CLI default is 8M. | pending |
| [`trivial/`](trivial/) | per-task constants, no training | 0.000201 |

`/workspace/references/measured_runs.md` records further measured configurations (a 37M generic
transformer, throughput per model size).
