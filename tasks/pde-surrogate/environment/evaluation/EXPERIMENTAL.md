# Experimental evaluation

Run these commands from the task directory. Use the original [release and materialization tools](../data/MATERIALIZE.md)
to prepare `TASK_DATA_DIR` for development and `TASK_PRIVATE_DIR` for verification.
In a separate operator Python environment with [pinned preprocessing dependencies](../data/requirements-experiment.txt),
prepare the measurements and the simulation validation windows.

```bash
python3 environment/data/prepare_experiments.py "$OPERATOR_DIR/experimental" \
  --sources "$OPERATOR_DIR/measurement-cache"
python3 environment/data/prepare_validation.py "$TASK_DATA_DIR" "$OPERATOR_DIR/simulation-validation"
mkdir -p "$TASK_PRIVATE_DIR/experimental"
cp -R "$OPERATOR_DIR/experimental/test" "$TASK_PRIVATE_DIR/experimental/"
```

The [experimental lock](../data/experiments.lock.json) records archive and processed-file checksums,
acquisition roles, and the exact evaluation indices. The experimental data are evaluation-only.
The test verifier receives the 15-window test role. The validation broker receives the 19-window
validation role and the 585 simulation validation windows. Keep operator data and reports outside
the agent workspace.

## Verification modes

Harbor selects combined evaluation when the mounted experimental test manifest is present and simulation
evaluation otherwise. Set `PDE_EVALUATION_MODE` explicitly to require a mode. For an operator run inside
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
[`legacy.py`](../../tests/legacy.py)), and `report_sha256`. The verifier requires the operator-pinned
receipt hash and checks the canonical case IDs, forecast lengths, and all four group scores.

```bash
python3 /tests/evaluate.py --mode combined --reuse-simulation \
  --submission /private/frozen-submission --experiment /private/data/experimental/test \
  --legacy-receipt /private/archive/receipt.json --receipt-sha256 "$RECEIPT_SHA256" \
  --archived-report /private/archive/report.json --output /logs/combined-reuse
```

The reuse run performs inference on the 15 measured windows and its determinism subset. For a full
historical replay omit `--reuse-simulation` and provide simulation data. New packages follow the
[current manifest contract](../contract.md).

## Continuous validation

Create a per-run mailbox with `inbox` and `responses` directories and a marker named
`responses/enabled`. Point `TASK_FEEDBACK_INBOX` and `TASK_FEEDBACK_RESPONSES` in the runner
environment at those absolute paths. The response mount is read-only for the agent. In a separate
offline verifier container, mount the mailbox at `/queue`, the two validation views under
`/private`, and a private writeable report directory at `/ledger`.

```bash
python3 /tests/feedback.py --queue /queue --ledger /ledger \
  --simulation /private/simulation-validation --experiment /private/experimental-validation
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
    cd /workspace/baseline/starter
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
