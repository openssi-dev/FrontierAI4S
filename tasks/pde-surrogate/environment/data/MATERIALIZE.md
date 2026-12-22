# Prepare the PDE Surrogate data

Prepare separate directories for the agent and verifier on a host with network access. The agent
mounts only training and validation data. The verifier reads the held-out files from its own
read-only mount.

## Prepare data with the runner

From the repository root, with the [runner configured](../../../../EVALUATING.md):

```bash
data_root=/data/pde-surrogate
runner/prepare.sh pde-surrogate "$data_root"
```

This command fetches the pinned training heads, fills the train/validation pools,
materializes the complete upstream simulation verifier view and stages both experimental
roles. It writes `TASK_DATA_DIR` and `TASK_PRIVATE_DIR` to the runner environment file.
Add `$data_root` to `MOUNT_ROOTS` if it is outside `EVAL_ROOT`.

- `agent/` holds the four simulation sources and the release and materialization receipts.
- `verifier-upstream/` holds the original simulation verifier data and the measured
  test cohort in `experimental/test/`.
- The broker mounts only `verifier-upstream/simulation-validation/` and
  `verifier-upstream/experimental/validation/` read-only.
- `measurement-cache/` holds the source downloads. Existing staged roles are checked
  against the lock on repeat runs. Use a fresh root to replace an incompatible split.

For an existing complete `agent` and `verifier-upstream` layout, install
[the preprocessing pins](experimental/requirements-experiment.txt) and run
`python3 environment/data/prepare_combined.py "$data_root"` from the task directory.

## Sources and file layout

The [Hugging Face release](https://huggingface.co/datasets/openssi-dev/frontierai4s-pde-surrogate)
is pinned by [download-source.json](download-source.json). Its `train/` subtree contains the
training and validation heads of nine corpus files, with normalization statistics computed only
from those trajectories. Its `eval/` subtree contains the held-out tails. Both subtrees are public
at the source. Only the training heads go into the agent directory.

The other files come directly from the revisions listed in
[sources.lock.json](sources.lock.json). The materializer checks the release manifest against the
pin and its members against their SHA-256 digests. It checks upstream file sizes, available
SHA-256 digests, and the trajectory counts. You can use `--verify-only` with the upstream
commands to check an existing download.

Each file lands under its source directory, for example `ape2d-full/<name>.hdf5` or
`well-active_matter/data/train/<name>.hdf5`. The agent's entrypoint checks that any shared
corpus files in its mount contain only training and validation trajectories. See
[upstream licenses and attribution](UPSTREAM_LICENSES.md) for usage terms.

## Preparation code

Run `materialize.py` and `prepare_combined.py` from this directory or use the runner above.
The shared manifests and locks live beside them. `simulation/` builds splits and validation windows,
`experimental/` prepares measured cohorts, and `release/` builds and publishes pinned data releases.
