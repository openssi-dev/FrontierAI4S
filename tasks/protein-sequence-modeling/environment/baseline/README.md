# Baselines

The primary baseline is the [ESM-2 8M starter](starter/README.md) trained from scratch. The pretrained ESM-2 35M result (0.32697709) is an external comparison. Participants cannot use those weights.

## Workspace examples

These implementations run in this workspace and publish a package that follows
`/workspace/contract.md`. See each implementation’s `RESULTS.md` for details. No weights
are shipped.

| Example | Description | Raw test score |
| --- | --- | ---: |
| [`starter/`](starter/) | ESM-2 8M trained from scratch | [0.37791659](starter/RESULTS.md) |
| [`trivial/`](trivial/) | per-task constants, no training | 0.000201 |

`/workspace/references/measured_runs.md` records further measured configurations (a 37M generic
transformer, throughput per model size).
