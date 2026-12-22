# Verifier

Harbor runs `test.sh` in the separate verifier environment. The evaluation wrapper calls
`main_verifier.py` for the original held-out simulation cases from `/private/data`. Combined mode requires
`/private/data/experimental/test/manifest.json`. Missing measurements fail setup.
Bubblewrap or an unprivileged runner uid isolates inference from the held-out targets. The
container runs offline. The default inference limit is four hours and includes the determinism
check. `PDE_SURROGATE_INFERENCE_TIMEOUT_SECONDS` and `PDE_SURROGATE_SPLIT_MANIFEST` override the
inference limit and split manifest. `PDE_EVALUATION_MODE` can explicitly select `simulation`,
`experimental` or `combined`. See the [operator guide](../environment/evaluation/EXPERIMENTAL.md).

The verifier writes the raw rollout reward to both `score` and `reward` in `reward.json`.
`report.json` records scores by case and group, inference time, joint-channel nRMSE, and errors
by rollout step and channel. The original simulation verifier also writes `status.json` with its
isolation and determinism checks. Combined reports include both component scores and per-PDE
diagnostics. These files are under `/logs/verifier/` and stay with the operator.

Missing or invalid model outputs count as failed cases with VRMSE 10. A submission rule violation
produces a reward of 0. Setup and scorer errors exit with status 2 and identify the failing stage.

Run the data-free unit tests from the task directory with the dependencies in
[requirements.txt](requirements.txt):

```bash
bash tests/run_unit_tests.sh
```

Show the data release checker's usage with:

```bash
python3 tests/check_release_leakage.py --help
```

With the task runtime installed and verifier data prepared, run the verifier locally with:

```bash
python3 tests/main_verifier.py \
  --submission /path/to/submission --data "$TASK_PRIVATE_DIR" \
  --manifest environment/data/split.json --output /path/to/verifier-logs
```
