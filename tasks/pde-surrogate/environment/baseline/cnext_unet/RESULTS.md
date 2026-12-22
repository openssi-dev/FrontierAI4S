# CNextU-Net starter results

## Combined evaluation

| Split | Simulation | Measured | Combined | Simulation windows | Measured windows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 0.366786 | 0.356294 | **0.364687** | 585 | 19 |
| Test | 0.347956 | 0.350299 | **0.348425** | 1,085 | 15 |

The verifier weights unrounded simulation and measured scores by 0.8 and
0.2 respectively. Both splits used the same frozen submission. All 1,704
windows scored, every inference call exited successfully and all four
component replays passed the verifier's determinism checks under Bubblewrap.

## Checkpoint selection

The [three-A6000 run](README.md#reproduce-the-three-gpu-run) completed
200 epochs. Recorded epoch times totalled 5 h 9 min, excluding conversion,
packaging and replay. Checkpoint selection minimized PDEArena one-step
validation MSE across 2,000 windows. Combined rewards were computed after
selection and played no part in choosing the checkpoint.

| Epoch | Training MSE | Validation MSE | Use |
| --- | ---: | ---: | --- |
| 199 | 0.001222543 | 0.001626256 | Selected `best.pt` |
| 200 | 0.001219890 | 0.001640487 | Final training state |

The recorded verifier submission SHA-256 was
`ff4a71cf6e7d145c1da3c962f01e9dee5f66fe16e30181a8307e25d0e697d35b`. This identifies the evaluated package.
Fresh training runs can produce different weights. No weights are distributed.

Follow the [training and packaging commands](README.md) and the
[operator replay](../../../tests/OPERATOR.md#combined-baseline-replay).
The original run used staged windows. The replay uses the corresponding
simulation indices and measured manifests pinned by the
[experimental lock](../../data/experiments.lock.json).

## Historical simulation results

The recipe in `README.md` was run from scratch on PDEArena Navier-Stokes on one H100, in the task's
development image with the pinned `the_well` source. All 200 epochs took 10.1 h, about 3 minutes
per epoch. The best-validation checkpoints were packaged with `package.py` and replayed by the
task's independent verifier on all 1,085 held-out cases.

| checkpoint | PDEArena VRMSE | reward |
| --- | ---: | ---: |
| best validation within the first 124 epochs (epoch 120; the task author's 12-hour A100 run stopped there) | 0.2968 | **0.3447** |
| best validation over all 200 epochs | 0.2821 | 0.3466 |

Per group, epoch-120 checkpoint:

| group | mean VRMSE | group reward |
| --- | ---: | ---: |
| pretraining corpus (16 PDE families; the PDEArena model or persistence) | 1.188 | 0.308 |
| PDEArena Navier-Stokes (the dataset the model is trained on) | 0.297 | 0.509 |
| The Well: active matter (persistence) | 1.523 | 0.272 |
| The Well: turbulent radiative layer (persistence) | 1.358 | 0.289 |
| **reward** | | **0.3447** |

The task author's run of the same recipe (A100-40GB, stopped by a 12-hour cap at epoch 124,
best-validation epoch 120) scored 0.3446, with PDEArena VRMSE 0.2978.

On the turbulent radiative layer, the author's run of `train_trl2d.sh` reached VRMSE 0.6743 (not re-run in this setup). Released checkpoints replayed under the task
protocol for comparison are in `/workspace/references/released_models.md`.

Weights are not shipped. Every model you submit must be trained from random initialization.
