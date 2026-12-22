# PDE Surrogate

Solving the equations that govern fluids, reactions and waves can be computationally expensive.
A fast, accurate surrogate could make it practical to run more simulations across different
dynamics, grids and boundary conditions.

Train one autoregressive model from scratch from four context frames and physical metadata. The
same model forecasts across the simulation corpus, three transfer datasets, and measured flow,
transport and reaction observations.

## Data

| Source | Simulations | License |
| --- | --- | --- |
| `thuerey-group/pde-transformer-ape2d-full` | 2D equation corpus | MIT |
| `pdearena/NavierStokes-2D` | Buoyant Navier-Stokes flow | MIT |
| `polymathic-ai/active_matter` | Active nematic dynamics from The Well | CC-BY-4.0 |
| `polymathic-ai/turbulent_radiative_layer_2D` | Radiatively cooling mixing layers from The Well | CC-BY-4.0 |

The agent gets read-only training and validation pools for all four sources. The held-out test
trajectories are private to the verifier during a run. The split and source revisions are
recorded in [split.json](environment/data/split.json) and [sources.lock.json](environment/data/sources.lock.json).

| Split | Simulation | Experimental |
| --- | ---: | ---: |
| Training trajectories | 10,115 | 0 |
| Validation windows | 585 | 19 |
| Test windows | 1,085 | 15 |
| Long-rollout windows | 270 | 0 |

The measurement adapters map lipid FRAP to a masked fluorescence deficit for Diffusion,
MDCK barrier assays to cell density for Fisher–KPP, interface PIV to vorticity for
Kolmogorov Flow, and the NTNU flume to a one-dimensional optical elevation projection
for KdV. Validation and test use independent acquisition parents. The
[experimental lock](environment/data/experiments.lock.json) pins sources and processed roles.

The [pinned Hugging Face release](https://huggingface.co/datasets/openssi-dev/frontierai4s-pde-surrogate)
contains the derived files for the split. Use [runner/prepare.sh](../../runner/prepare.sh) and
follow the [data preparation guide](environment/data/MATERIALIZE.md) to complete both data
directories from the pinned upstream sources. The [experimental setup](tests/OPERATOR.md) describes the fifth group and evaluation modes.

## Workspace

- [CNextU-Net](environment/baseline/cnext_unet/README.md) is the official starter.
  It trains on PDEArena Navier-Stokes and uses persistence for experimental inputs.
- [Small U-Net](environment/baseline/small_unet/README.md) exercises training, packaging and replay.
  The [released-model references](environment/references/released_models.md) and the papers below
  provide further comparisons. Submissions must use randomly initialized weights.
- [Development evaluation](environment/evaluation/README.md) builds validation rollouts and uses
  the same scorer as the verifier.
- The [submission contract](environment/contract.md) specifies the model package, input and
  output formats, and inference rules. Publish the package to `/workspace/submission`.

## Evaluation

The separate verifier runs the submitted `infer.sh` on 1,085 simulation and 15 experimental test windows. It compares
each predicted frame with the target using variance-normalized root mean square error (VRMSE).
This scales the error by how much the true field varies across the grid. Missing or invalid
predictions receive the maximum error.

The corpus and each transfer dataset form four equally weighted simulation groups. Within a group,
the verifier averages the per-dataset VRMSE, bounds it to [0.01, 10] and applies
`(1 − log10(VRMSE)) / 3`. The experimental datasets form a fifth group. Spatial reductions use
the measurement masks. The combined score is `0.8 × simulation_score + 0.2 × experimental_score`.
The operator report includes both components and the per-PDE scores.

### Baseline replay under the combined protocol

Both NumPy controls ran on CPU at `d8b9e77` with Python 3.12.16, NumPy 2.3.5,
h5py 3.15.1 and Bubblewrap isolation. Validation covered 585 simulation and
19 measured windows. Test covered 1,085 simulation and 15 measured windows.
Every inference call exited successfully, all windows scored, and both
components passed exact replay on the verifier's determinism subsets.
The [official CNextU-Net starter](environment/baseline/cnext_unet/RESULTS.md)
used three RTX A6000s for 200 epochs. Both splits used the epoch 199 package,
selected by one-step PDEArena validation MSE.
The small U-Net ran on one RTX A6000 with native PyTorch 2.14.0+cu126.
See the [training and replay commands](environment/baseline/small_unet/RESULTS.md).

| Split | Predictor | Simulation | Real-world | Combined |
| --- | --- | ---: | ---: | ---: |
| Validation | CNextU-Net (3 × A6000) | 0.366786 | 0.356294 | **0.364687** |
| Validation | Persistence | 0.301964 | 0.356294 | 0.312830 |
| Validation | Spatial Mean | 0.321340 | 0.318193 | 0.320710 |
| Validation | Small U-Net (A6000) | 0.319573 | 0.242666 | 0.304192 |
| Test | CNextU-Net (3 × A6000) | 0.347956 | 0.350299 | **0.348425** |
| Test | Persistence | 0.282681 | 0.350299 | 0.296204 |
| Test | Spatial Mean | 0.310539 | 0.313118 | 0.311055 |
| Test | Small U-Net (A6000) | 0.320126 | 0.233300 | 0.302760 |

The Spatial Mean row uses the repository's `control.py` with the last-frame
validity mask. The archived S001 result below comes from a separate package.
Their simulation scores agree to six decimal places, while their measured
scores differ.

Both controls’ test simulation scores match the historical values to four decimal
places (0.2827 and 0.3105, respectively). Combined rewards use unrounded
components. See the [reproduction commands](tests/OPERATOR.md#combined-baseline-replay)
and the [small U-Net](environment/baseline/small_unet/RESULTS.md) and
[CNextU-Net](environment/baseline/cnext_unet/RESULTS.md) runs.

### Historical simulation-only references

| Reference | Raw simulation reward |
| --- | ---: |
| Trivial control (spatial mean of the last frame) | 0.311 |
| Small U-Net (30k steps) | 0.313 |
| CNextU-Net (historical epoch 120) | 0.3447 |
| Frontier reference (PDE-Transformer SC-L + DPOT-Ti + Walrus + CNextU-net) | 0.392 |

These references use the four simulation groups and their published leaderboard anchors.

The archived Astra S001 spatial-mean package scores **0.300022 combined**, with
0.310539 on simulation and 0.257952 on the measured test windows.
[Archived submission](https://huggingface.co/datasets/s42chen/sci-run/tree/a19d17d5da5332b869c16af70d775928f8ed559c/tasks/pde-surrogate/pde-surrogate-astra-xhigh-1h100-48h-20261020b/submissions/S001)

### CUDA environment check

At `d8b9e77`, Apptainer 1.4.5 environments built from both CUDA recipes passed
offline import and version checks for all 20 pins, `pip check`, and matrix multiplication
on three RTX A6000s (driver 550.144.03, PyTorch 2.14.0+cu126). Two Burgers steps,
two atomic publications and isolated replay of all 15 experimental cases passed.
Bubblewrap needed a private mount namespace and explicit binds for `/dev/full`
and `libcuda.so.1`. Native Harbor/H100 execution remains to be verified.

## Running

Set up the runner, agent credentials, and `EVAL_ROOT` using the
[repository evaluation guide](../../EVALUATING.md). From the repository root, prepare both simulation and
experimental views and launch a trial. The runner starts an offline validation broker for
the trial and stops it on exit. See the [data guide](environment/data/MATERIALIZE.md)
and [feedback protocol](tests/OPERATOR.md).

```bash
runner/prepare.sh pde-surrogate /data/pde-surrogate
export MOUNT_ROOTS="${MOUNT_ROOTS:-} /data/pde-surrogate"
AGENT_KIND=codex HOURS=48 runner/run.sh pde-surrogate
```

## Limitations

The upstream datasets are public. The verifier keeps the held-out trajectories outside the agent
workspace, and the task rules restrict training and model selection to the designated pools.
Measurements cover specific apparatuses and parameter ranges. Optical processing, masks and
observation mappings affect how the measured forecasts should be interpreted.

## Citation and licenses

[Upstream licenses and attribution](environment/data/UPSTREAM_LICENSES.md) cover the MIT and
CC-BY-4.0 data and BSD-3-Clause `the_well` code.

- Holzschuh, Liu, Kohl, Thuerey. PDE-Transformer: Efficient and Versatile Transformers for Physics Simulations. ICML 2025. arXiv:2505.24717.
- Ohana et al. The Well: a Large-Scale Collection of Diverse Physics Simulations for Machine Learning. NeurIPS 2024 Datasets and Benchmarks. arXiv:2412.00568.
- Gupta, Brandstetter. Towards Multi-spatiotemporal-scale Generalized PDE Modeling (PDEArena). 2022. arXiv:2209.15616.
- Hao et al. DPOT: Auto-Regressive Denoising Operator Transformer for Large-Scale PDE Pre-Training. ICML 2024. arXiv:2403.03542.
- Koehler et al. APEBench: A Benchmark for Autoregressive Neural Emulators of PDEs. NeurIPS 2024 Datasets and Benchmarks.
- Herde et al. Poseidon: Efficient Foundation Models for PDEs. 2024. McCabe et al. Multiple Physics Pretraining. 2023. Li et al. Fourier Neural Operator. ICLR 2021.
