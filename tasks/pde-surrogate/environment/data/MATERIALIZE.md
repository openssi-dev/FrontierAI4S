# Data preparation

Use Python 3.12, curl and an operator data root outside the checkout. Allow disk space for the public source cache, the training-only view and staged evaluation arrays. Keep the source cache and all evaluation roots under operator control.

From `tasks/pde-surrogate`:

```bash
export DATA=/absolute/path/to/pde-surrogate
mkdir -p "$DATA"
python3.12 -m venv "$DATA/venv"
source "$DATA/venv/bin/activate"
python -m pip install -r environment/data/requirements.txt
python environment/data/materialize.py "$DATA" --workers 8
```

The materializer downloads source files at their checksum-pinned revisions, verifies the original simulation trajectories, and processes the four experimental sources. An existing verified public source cache can be supplied with `--cache`. For reuse via `--measurements`, put `fisher-csv.zip`, `ntnu-processed.zip`, and the two OSF `UVexp_Re*.mat` source files at the measurement root. The FRAP range downloader creates `frap/cheng-frap-samples` with the selected TIFF members. Measurement sources and processed role manifests are checked against the [evaluation lock](evaluation.lock.json).

| View | Location under `$DATA` | Access |
| --- | --- | --- |
| Simulation training | `agent` | Read-only agent mount |
| Hybrid validation | `validation` | Validation broker |
| Hybrid test | `verifier` | Held-out verifier |
| Canonical long-rollout simulation cases | `test_long` | Operator analysis |
| Feedback | `feedback/inbox` and `feedback/responses` | Agent mailbox and broker |
| Runner settings | `runner.env` | Runner configuration |

The training view clips the canonical trajectory ranges in source files that also hold evaluation trajectories. Evaluation stages separate input and truth files from each selected case. Reuse the same cached source files on a filesystem supporting hardlinks if you want to avoid duplicating complete training shards.

## Validation broker

From `tasks/pde-surrogate`, build the verifier image and mount only the validation role, the mailbox and a private ledger:

```bash
docker build -t pde-surrogate-verifier -f tests/Dockerfile .
mkdir -p "$DATA/ledger"
docker run --rm --network none --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  -v "$DATA/validation:/private/data:ro" -v "$DATA/feedback:/queue" -v "$DATA/ledger:/ledger" \
  pde-surrogate-verifier python /tests/feedback.py --data /private/data --queue /queue --private /ledger
```

Allocate a fresh mailbox and ledger for each research run. Create `inbox` and `responses` inside the new mailbox and copy the `enabled` file to its `responses` directory. Set `TASK_FEEDBACK_INBOX` and `TASK_FEEDBACK_RESPONSES` in that run's environment file to the respective paths, and mount the same mailbox into the broker.

## Harbor smoke check

Build a persistence package from the task directory:

```bash
python environment/baseline/control.py package persistence "$DATA/persistence"
```

From the repository root, with the Harbor runner image available:

```bash
mkdir -p "$DATA/harbor"
GPUS=task EVAL_ROOT="$DATA/harbor" MOUNT_ROOTS="$DATA" DATA_ENV_FILE="$DATA/runner.env" \
  runner/run_verify.sh pde-persistence pde-surrogate "$DATA/persistence"
```

The trial evaluates all 750 held-out windows. Keep the verifier report and inference logs in operator custody.
