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

The Fisher MDCK and Cheng FRAP Zenodo archives are downloaded from the
[pinned Hugging Face mirror](https://huggingface.co/datasets/openssi-dev/frontierai4s-pde-surrogate/tree/afd79f396a7f8b864e16a29e93c67f39f83160c4).
Preparation verifies both archives by SHA-256 and checks the four extracted FRAP images against
the experimental lock. A fresh cache needs about 1.28 GB for the two archives. Existing verified
archives and extracted images are reused.

For an existing complete `agent` and `verifier-upstream` layout, install
[the preprocessing pins](experimental/requirements-experiment.txt) and run
`python3 environment/data/prepare_combined.py "$data_root"` from the task directory.

## Check the combined release

Run this from the task directory to verify the pinned HF metadata before downloading payloads.

```bash
python3 environment/data/materialize.py /data/pde-surrogate/agent --from-release --subtree train --plan
```

The [combined manifest](https://huggingface.co/datasets/openssi-dev/frontierai4s-pde-surrogate/blob/84fa085b61631b54150efb1ef06d027e427ee98a/combined-v1/manifest.json)
binds the simulation inventory to the split, source and training locks, experimental lock and
preprocessing requirements. Preparation stops if any checked-in copy differs. The release
receipt records the HF revision and both manifest digests. The simulation payload is unchanged.
The runner still fetches observations from their original sources and stages them outside the agent
mount. Use a fresh root when switching from a training-only cache that lacks validation trajectories.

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
