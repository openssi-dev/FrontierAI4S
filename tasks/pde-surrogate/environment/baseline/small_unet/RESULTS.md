# Small U-Net smoke baseline

## Combined protocol on one RTX A6000

At `d8b9e77`, 30,000 steps took 2505.3 seconds on one 48 GB
RTX A6000. Seed 0, batch 8, width 32, crop 128 and learning rate 0.001
match the historical recipe. The 122 verified training shards supplied
193,827 windows across all 19 datasets. The run used the final checkpoint.

| Split | Simulation | Real-world | Combined |
| --- | ---: | ---: | ---: |
| Validation | 0.319573 | 0.242666 | 0.304192 |
| Test | 0.320126 | 0.233300 | 0.302760 |

Both splits used one sealed submission. All 585 + 19 validation windows
and 1,085 + 15 test windows scored with zero failures. Both components
passed deterministic replay under Bubblewrap. The test simulation reward
differs from the published H100 value of 0.3127 by **+0.007426**.
This is a single run on different hardware.

Weights SHA-256: `930175812ae61548f5920f11a8cdd9a68f4407c9c15f21bda173431db8d1d40e`
Submission fingerprint: `00569dbbb688f133df7ad38dff0ddc424827636e7d1897d8587e1612d5f41d14`

### Native CUDA reproduction

From the task directory, use Python 3.12.16 and a single allocated A6000.
Set `TASK_DATA_DIR` to the verified training view, `OPERATOR_DIR` to the
prepared operator directory and `GPU_UUID` to the allocated device UUID.
The run used driver 550.144.03 and the following native packages.

```bash
set -eu
python3 -m venv --copies "$OPERATOR_DIR/venv"
source "$OPERATOR_DIR/venv/bin/activate"
python -m pip install numpy==2.4.6 h5py==3.16.0
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.14.0+cu126
export CUDA_VISIBLE_DEVICES="${GPU_UUID:?}" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python environment/baseline/small_unet/train.py --device cuda --data "$TASK_DATA_DIR" \
  --manifest environment/data/split.json --out "$OPERATOR_DIR/train" \
  --steps 30000 --batch 8 --width 32 --crop 128 --lr 1e-3 --seed 0
python environment/baseline/small_unet/publish.py "$OPERATOR_DIR/train" "$OPERATOR_DIR/submission"
for role in validation test; do
  python tests/evaluate.py --mode combined --split "$role" \
    --submission "$OPERATOR_DIR/submission" --scratch /tmp \
    --staged-simulation "$OPERATOR_DIR/simulation-$role" \
    --experiment "$OPERATOR_DIR/experimental/$role" --output "$OPERATOR_DIR/$role"
done
```

See [staging instructions](../../../tests/OPERATOR.md#combined-baseline-replay) for both splits.

### Historical H100 recipe

Use one visible H100 in the default
[development image](../../Dockerfile) with the prepared agent pools.
Mount a writable package directory at `/packages` and a fresh research
directory at `/workspace/research`.

```bash
set -eu
python3 -c 'import torch; assert torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name(0)'
cd /workspace/baseline/small_unet
python3 train.py --device cuda --data /workspace/data --manifest /workspace/data/split.json \
  --out /workspace/research/starter --steps 30000 --batch 8 --width 32 \
  --crop 128 --lr 1e-3 --seed 0
python3 publish.py /workspace/research/starter /packages/starter
```

Run the [two-split replay](../../../tests/OPERATOR.md#combined-baseline-replay) with this
last-step package. Compare the held-out simulation component with 0.3127.

## Historical simulation results

The recorded command in `README.md` (30,000 steps, batch 8, width 32, crop 128, lr 1e-3, seed 0)
was trained on one H100 in the task's development image (24 minutes). The package was published with
`publish.py` and replayed by the task's independent verifier on all 1,085 held-out cases.

| group | mean VRMSE | group reward |
| --- | ---: | ---: |
| pretraining corpus (16 PDE families) | 0.950 | 0.341 |
| PDEArena Navier-Stokes | 0.872 | 0.353 |
| The Well: active matter | 1.458 | 0.279 |
| The Well: turbulent radiative layer | 1.464 | 0.278 |
| **reward** (mean of the four groups) | | **0.3127** |

Scale, for comparison (same protocol):

| predictor | reward |
| --- | ---: |
| persistence (repeat the last frame) | 0.2827 |
| spatial mean of the last frame | 0.3105 |
| Small U-Net (this directory) | 0.3127 |
| CNextU-net baseline (`../cnext_unet/RESULTS.md`) | 0.3447 |
| exact continuation | 1.0 |

The task author's own run of the same recipe (A100-40GB, 40 minutes) scored 0.3139. The
difference is one seed on different hardware. No seed band is claimed, and the package's weights
are not shipped.
