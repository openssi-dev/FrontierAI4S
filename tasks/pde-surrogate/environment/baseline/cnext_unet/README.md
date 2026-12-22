# CNextU-Net starter

The official starter trains from scratch on PDEArena Navier–Stokes and scores
**0.364687 on Combined validation** and **0.348425 on Combined test**.
See [results and checkpoint selection](RESULTS.md) for the component scores.

The network rolls out three-channel simulation cases autoregressively. It repeats
the last context frame on simulations with other channel counts and on every
measured case. The measured score therefore matches the persistence control.

## Reproduce the three-GPU run

Use the task development image with the prepared agent mount at `/workspace/data`,
a writable research directory and three BF16-capable CUDA GPUs. The recorded
run used Apptainer on one node with three RTX A6000s. Allow about 32 GiB of
host RAM per process during initialization. Each worker caches its own frames.

Run in Bash inside the development environment. Start with a fresh research
directory for a new run. The converter computes normalization from training data.

```bash
set -eu
cd /workspace/baseline/cnext_unet
root=/workspace/research/cnext_unet
dataset="$root/well-pdearena_navier_stokes_2d"
run="$root/ddp"
python3 convert_pdearena_to_well.py --data /workspace/data \
  --manifest /workspace/data/split.json --out "$dataset"
export OMP_NUM_THREADS=3 NCCL_SOCKET_IFNAME=lo PYTHONUNBUFFERED=1
torchrun --nnodes=1 --nproc-per-node=3 --rdzv-backend=c10d \
  --rdzv-endpoint=127.0.0.1:0 train_pdearena.py \
  --data "$dataset" --out "$run" --epochs 200 --batch 64
python3 package.py --run "$run" --checkpoint best.pt --dataset-dir "$dataset" \
  --dataset-name pdearena/navier_stokes_2d --out /workspace/submission
```

To resume, keep the converted dataset and repeat the same training command.
`latest.pt` restores the epoch and optimizer. Package `best.pt` after training.
Keep the submission unchanged for both evaluation splits. The operator runs
the [combined replay](../../../tests/OPERATOR.md#combined-baseline-replay)
outside the agent environment.

## Training configuration

| Setting | Recorded value |
| --- | --- |
| Model | The Well `UNetConvNext`, 42 initial features, two blocks per stage, 18,573,453 parameters |
| Inputs and target | Four 128 × 128 frames of `u`, `velocity_x`, `velocity_y` stacked into 12 channels, predicting the next three channels |
| Data | 5,200 training and 200 validation trajectories, ten overlapping windows each |
| Objective | One-step MSE on z-scored fields |
| Initialization and order | PyTorch seed 0, training shuffle seeded by the one-based epoch number |
| Parallelism | PyTorch DDP with NCCL and BF16 autocast, global batch 64 split 22/21/21, gradients weighted by local sample count |
| Optimizer | AdamW, weight decay 0.0001, 813 updates per epoch |
| Schedule | Linear warm-up from 0.001 to 0.01 over epochs 1–5, then cosine decay to 0.001 at epoch 200 |

## Other training scripts

The [historical single-GPU results](RESULTS.md#historical-simulation-results)
used The Well's Hydra trainer. The image includes its source at `/opt/the_well`
(commit `ad50de0e8861380d7c4d62c0503c654710f026e7`). After conversion,
the historical PDEArena command from this directory is

```bash
WELL_EXTRA_DATASETS=pdearena_navier_stokes_2d \
  bash train_dataset.sh pdearena_navier_stokes_2d turbulent_radiative_layer_2D 200
```

`register_local_dataset.py` registers the converted dataset. The Hydra
wrapper links its test directory to validation in the agent workspace,
so its closing test pass reports validation metrics. `train_trl2d.sh`
trains a separate model for The Well's turbulent radiative layer.
