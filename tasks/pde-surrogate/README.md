# PDE Surrogate

Train one surrogate from scratch to forecast time-dependent fields across fluids, reactions and waves. The model receives four context frames and case metadata. It predicts the requested future frames in the case's observation space. A single submission covers every dataset.

## Data

Training uses 10,115 simulation trajectories across 12 PDE families and 19 dataset IDs. Validation and test use the simulation and experimental cases listed below. Counts in the validation and test columns are forecast windows. [Training sources](environment/data/training.lock.json) · [Evaluation split](environment/data/split.json) · [Evaluation provenance](environment/data/evaluation.lock.json)

| PDE family | Simulation train trajectories | Validation windows | Test windows |
| --- | ---: | ---: | ---: |
| Burgers | 480 | 20 simulation | 100 simulation |
| Gray–Scott, eight variants | 648 | 72 simulation | 200 simulation |
| Kuramoto–Sivashinsky | 540 | 60 simulation | 50 simulation |
| Swift–Hohenberg | 480 | 20 simulation | 100 simulation |
| Decaying Turbulence | 540 | 60 simulation | 50 simulation |
| Navier–Stokes | 5,200 | 200 simulation | 200 simulation |
| Active Matter | 175 | 24 simulation | 26 simulation |
| Turbulent Radiative Layer | 72 | 9 simulation | 9 simulation |
| Diffusion | 480 | 1 experiment | 1 experiment |
| Fisher–KPP | 480 | 8 experiment | 8 experiment |
| Kolmogorov Flow | 540 | 4 experiment | 4 experiment |
| Korteweg–de Vries | 480 | 6 experiment | 2 experiment |
| **Total** | **10,115** | **484** | **750** |

| Experiment | Forecast observation |
| --- | --- |
| Diffusion | Relative fluorescence deficit during early recovery of a bleached lipid bilayer. The mask restricts scoring to a 5 µm radius around the measured bleach center. [Cheng et al.](https://zenodo.org/records/7963395) |
| Fisher–KPP | MDCK cell density in cells/mm² from independent barrier assays. The model predicts the measured density on the 150 × 150 grid. [MDCK dataset](https://zenodo.org/records/10594283) |
| Kolmogorov Flow | Out-of-plane vorticity in s⁻¹, computed by a centered spatial curl of measured interface velocities on the central 52 × 52 grid. [Schatz laboratory recordings](https://doi.org/10.17605/osf.io/tez6c) |
| Korteweg–de Vries | Framewise long-wave projection of measured optical elevation in metres, sampled along the flume. There is one observed spatial axis and one elevation channel. [NTNU flume dataset](https://doi.org/10.18710/MRTNPI) |

Each experimental split uses distinct acquisition parents. Experimental observations are reserved for evaluation. The training mount contains only the listed simulation trajectories, and the validation and test mounts belong to separate operator processes.

## Workspace

- [Starter](environment/baseline/starter/README.md) provides a channel-shared U-Net and a deterministic persistence package for environment checks.
- [Submission contract](environment/contract.md) specifies the input metadata, output shape and package files. Publish one fixed predictor in `/workspace/submission`.
- [Validation workflow](environment/evaluation/README.md) provides up to five requests per run for the aggregate validation reward. The operator runs the broker separately.

## Evaluation

The verifier runs `infer.sh` in a separate offline environment. Each channel and forecast lead uses spatial mean squared error divided by unbiased target variance plus `1e-7`. The root of that ratio is capped at 10. Experimental masks restrict the spatial reduction to supported observations. Missing or invalid predictions receive the maximum error for the case.

The verifier averages over channels, leads and cases within each dataset. APE2D, PDEArena, Well Active Matter and Well Turbulent Radiative Layer form four equally weighted groups. Within each group, datasets receive equal weight. The group reward is `(1 − log10(VRMSE)) / 3` with group VRMSE bounded to `[0.01, 10]`. The mean of the four group rewards is the official score. Subset, per-PDE and replay diagnostics are available to the operator.

## Running

Set up Harbor with the [repository evaluation guide](../../EVALUATING.md), and follow the [data preparation guide](environment/data/MATERIALIZE.md) to materialize the checksummed dataset views and start the validation broker. From the repository root:

```bash
GPUS=task DATA_ENV_FILE="$DATA/runner.env" AGENT_KIND=codex HOURS=48 runner/run.sh pde-surrogate
```

The data preparation guide includes a persistence smoke command that covers all 12 families without training.

## Limitations

The measurements are public and represent specific laboratories, apparatuses and parameter ranges. The evaluation mounts protect targets during a run. Public availability limits conclusions about contamination. The experimental targets represent measured or projected state variables. Optical processing, finite support and apparatus boundary conditions influence their interpretation. The flume target covers a selected long-wave elevation regime.

## Citation and licenses

The data sources, attributions and redistribution terms are listed in the [data licenses](environment/data/UPSTREAM_LICENSES.md).
