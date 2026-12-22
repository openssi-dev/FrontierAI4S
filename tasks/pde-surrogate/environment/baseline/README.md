# Baselines

Start with [CNextU-Net](cnext_unet/README.md). The small model in `starter/` is a smoke test.

Reference implementations verified in this setup. Each one runs in this workspace and publishes a
package that follows `/workspace/contract.md`. `RESULTS.md` in each directory holds the numbers
we reproduced with the independent verifier. No weights are shipped.

| baseline | what it is | Historical simulation reward |
| --- | --- | ---: |
| [`starter/`](starter/) | 473k-parameter channel-shared U-Net across every dataset; proves train → publish → replay | 0.3127 |
| [`cnext_unet/`](cnext_unet/) | The Well's CNextU-net recipe (18.6M) trained from scratch on PDEArena; one model per dataset | 0.3447 |

On the historical simulation test, persistence scores 0.2827, the spatial mean of the last frame 0.3105, and the exact
continuation 1.0.

## Combined baseline replay

Run from the task directory with a fresh operator output directory. Follow the
[operator guide](../evaluation/EXPERIMENTAL.md) to prepare the measured cohorts
and simulation validation inputs. Use the complete upstream verifier view for
test staging. Keep that view outside the development container.

```bash
set -eu
mkdir -p "$OPERATOR_DIR/packages"
for control in persistence mean; do
  python3 environment/baseline/control.py package "$control" "$OPERATOR_DIR/packages/$control"
done
python3 environment/evaluation/make_cases.py --data "$TASK_PRIVATE_DIR" \
  --manifest environment/data/split.json --split test --context-frames 4 \
  --input "$OPERATOR_DIR/simulation-test/input" --truth "$OPERATOR_DIR/simulation-test/truth"
```

For learned baselines, publish the [starter](starter/RESULTS.md) and
[CNextU-Net](cnext_unet/RESULTS.md) into separate package directories.
Use the same frozen package for both splits. In the official verifier image,
mount the operator inputs and packages read-only at `/private/replay` and
provide a writable `/logs` directory. Run the following in Bash.

```bash
set -eu
for name in persistence mean starter cnext_unet; do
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
