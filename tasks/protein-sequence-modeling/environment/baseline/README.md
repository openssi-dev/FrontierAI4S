# Baselines

The official baseline is **pretrained ESM-2 35M** fine-tuned to step 8,000 (seed 0), with a raw test score of **0.32697709**. It is a reference outside the participant leaderboard. Ranked submissions must train from scratch.

## Workspace examples

These implementations run in this workspace and publish a package that follows
`/workspace/contract.md`. `RESULTS.md` in each directory holds historical measurements. No weights
are shipped.

| Example | Description | Raw test score |
| --- | --- | ---: |
| [`starter/`](starter/) | Optional training example with an 8M default | — |
| [`trivial/`](trivial/) | per-task constants, no training | 0.000201 |

`/workspace/references/measured_runs.md` records further measured configurations (a 37M generic
transformer, throughput per model size).
