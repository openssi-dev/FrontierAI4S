# Experimental evaluation

The [runner preparation command](../environment/data/MATERIALIZE.md) stages all required views.
For manual baseline replays, set `OPERATOR_DIR` to `TASK_PRIVATE_DIR` or copy
`experimental/` and `simulation-validation/` from it into a separate operator directory.

The [experimental lock](../environment/data/experiments.lock.json) records archive and processed-file checksums,
acquisition roles, and the exact evaluation indices. The experimental data are evaluation-only.
The test verifier receives the 15-window test role. The validation broker receives the 19-window
validation role and the 585 simulation validation windows. Keep operator data and reports outside
the agent workspace.

## Verification modes

Harbor requires combined scoring by default. A missing test manifest stops the run.
Select `PDE_EVALUATION_MODE=simulation` explicitly for historical simulation replays.
For an operator run inside
the verifier container, mount inputs read-only under `/private` and use `--network none`.

```bash
python3 /tests/evaluate.py --mode combined --submission /workspace/submission \
  --simulation-data /private/data --experiment /private/data/experimental/test --output /logs/combined
python3 /tests/evaluate.py --mode experimental --submission /workspace/submission \
  --experiment /private/data/experimental/test --output /logs/experimental
python3 /tests/evaluate.py --mode simulation --split test_long --submission /workspace/submission \
  --simulation-data /private/data --output /logs/long
```

`--split test` is the default, and the simulation component uses the original four-group scorer.
`--staged-simulation` accepts a trusted operator-staged simulation tree with the canonical
input index for that role. The experimental scorer reduces errors over supported observations and
averages the four experimental datasets inside one group. The combined result is 80% simulation and
20% experimental. Case, component, and per-PDE diagnostics are written to the operator report.
Each measured replay sees only context frames, context masks, and forecast metadata. The verifier
separates windows from the same recording into separate inference calls.

### Reuse a historical simulation report

For a frozen historical submission, the operator authenticates its original archive and makes a receipt
with schema `pde-surrogate-legacy-receipt/v1`. Record its HTTPS `archive` URL, `package_sha256`
(the sealed file and executable-bit fingerprint from `legacy.package_id`),
`simulation_manifest_sha256`, `simulation_scorer_sha256` (the original grader digest in
[`legacy.py`](verifier/legacy.py)), and `report_sha256`. The verifier requires the operator-pinned
receipt hash and checks the canonical case IDs, forecast lengths, and all four group scores.

```bash
python3 /tests/evaluate.py --mode combined --reuse-simulation \
  --submission /private/frozen-submission --experiment /private/data/experimental/test \
  --legacy-receipt /private/archive/receipt.json --receipt-sha256 "$RECEIPT_SHA256" \
  --archived-report /private/archive/report.json --output /logs/combined-reuse
```

The reuse run performs inference on the 15 measured windows and its determinism subset. For a full
historical replay omit `--reuse-simulation` and provide simulation data. New packages follow the
[current manifest contract](../environment/contract.md).

## Continuous validation

The standard runner starts a separate CPU broker before agent startup. It mounts only
the two validation views, checks their pinned manifests and isolation, and creates the
readiness marker. Each trial has its own inbox, read-only response directory and
private cache. The runner stops the broker when the trial exits.

For manual operation, mount separate mailbox directories at `/queue/inbox` and
`/queue/responses` in an offline verifier container. Bind the same directories using
`TASK_FEEDBACK_INBOX` and `TASK_FEEDBACK_RESPONSES` on the development side.
Provide private writable space for `/ledger` and evaluation scratch.

```bash
python3 /tests/feedback/broker.py --enable --queue /queue --ledger /ledger \
  --simulation /private/simulation --experiment /private/experimental
```

Agents request validation with `python3 /workspace/evaluation/request_feedback.py /workspace/submission`.
Read the ticket's JSON in `/workspace/feedback/responses` for its status and, for an eligible run,
one aggregate reward rounded to three decimal places. Identical packages reuse the cached reply.

## Runtime profiles and H100 smoke check

The default runner uses the CUDA images. For optional CPU smoke tests set `GPUS=0`,
`PDE_AGENT_DOCKERFILE=environment/Dockerfile.cpu` and `PDE_VERIFIER_DOCKERFILE=tests/Dockerfile.cpu`
in the runner environment file. On an H100 host, build both default images from the task directory.

```bash
docker build -f environment/Dockerfile -t pde-surrogate-dev .
docker build -f tests/Dockerfile -t pde-surrogate-verifier .
docker run --rm --gpus all --network none --entrypoint bash \
  -v "$TASK_DATA_DIR/ape2d-full:/workspace/data/ape2d-full:ro" \
  -v "$OPERATOR_DIR/smoke:/smoke" pde-surrogate-dev -ec '
    python3 -c "import neuralop, pdetransformer, scipy, the_well, torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
    cd /workspace/baseline/small_unet
    python3 train.py --data /workspace/data --manifest /workspace/data/split.json \
      --out /smoke/starter --datasets ape2d/burgers --steps 2 --batch 1 --width 8 --crop 32 --device cuda
    python3 publish.py /smoke/starter /smoke/submission
    python3 publish.py /smoke/starter /smoke/submission
  '
docker run --rm --gpus all --network none \
  --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  -v "$OPERATOR_DIR/smoke:/smoke" -v "$TASK_PRIVATE_DIR:/private/data:ro" \
  pde-surrogate-verifier bash -ec '
    python3 -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
    python3 /tests/evaluate.py --mode experimental --submission /smoke/submission \
      --experiment /private/data/experimental/test --output /smoke/replay
    python3 -c "import json; r=json.load(open(\"/smoke/replay/report.json\"))[\"experimental\"]; assert r[\"n_cases\"] == 15 and r[\"n_failed\"] == 0 and r[\"determinism_passed\"]"
  '
```

## Combined baseline replay

Run from the task directory with a fresh operator output directory. Follow the setup above to prepare the measured cohorts
and simulation validation inputs. Use the complete upstream verifier view for
test staging. Keep that view outside the development container.

```bash
set -eu
mkdir -p "$OPERATOR_DIR/packages"
for control in persistence mean; do
  python3 environment/baseline/controls/control.py package "$control" "$OPERATOR_DIR/packages/$control"
done
python3 environment/evaluation/make_cases.py --data "$TASK_PRIVATE_DIR" \
  --manifest environment/data/split.json --split test --context-frames 4 \
  --input "$OPERATOR_DIR/simulation-test/input" --truth "$OPERATOR_DIR/simulation-test/truth"
```

For the [official starter](../environment/baseline/cnext_unet/README.md),
export the development container's `/workspace/submission` to the host at
`$OPERATOR_DIR/packages/cnext_unet`. Keep verifier data out of the development
container. The loop below runs the starter alone. To replay all baselines,
also export the [small U-Net](../environment/baseline/small_unet/RESULTS.md)
as `packages/starter` and set `names=(persistence mean starter cnext_unet)` in the loop setup.
Use the same frozen package for both splits. In the official verifier image,
mount the operator inputs and packages read-only at `/private/replay` and
provide a writable `/logs` directory. Run the following in Bash.

```bash
set -eu
names=(cnext_unet)
for name in "${names[@]}"; do
  for role in validation test; do
    python3 /tests/evaluate.py --mode combined --split "$role" \
      --submission "/private/replay/packages/$name" \
      --staged-simulation "/private/replay/simulation-$role" \
      --experiment "/private/replay/experimental/$role" \
      --output "/logs/$name-$role"
  done
done
```

For the native CPU control replay, use `tests/evaluate.py` from the task
directory, replace `/private/replay` and `/logs` with the operator directory,
and select only `persistence mean`. The verifier checks each staged index
against the pinned split. Check both component reports for zero failed cases,
successful inference exit codes and `determinism_passed`. Compare only the
test `simulation_score` with the historical four-group reward.
