# Self-service development evaluation

Run a trusted development package on the labeled tune split. The command
stages label-free inputs, runs `infer.sh` twice in separate output directories
and matches predictions by example ID. The second pass swaps and shuffles
human and yeast PPI pairs and retains one example per other task. This local
command runs with your permissions and does not sandbox the package.

```bash
python3 /workspace/evaluation/score.py \
    --submission /workspace/submission \
    --labels /workspace/data/tune \
    --stats /workspace/data/stats.json
```

With `--submission`, each output directory must independently satisfy the
[512 MiB limit](../contract.md#invocation), including auxiliary files.
A violation stops scoring. Saved predictions alone cannot establish what
other files a package wrote during inference.

To score existing outputs, replace `--submission ...` with
`--predictions OUT/predictions --swapped-predictions SWAPPED_OUT/predictions`.
Alternatively, place `yeast_ppi_swapped.jsonl` and `human_ppi_swapped.jsonl`
in the original predictions directory. Each pair's probability is
`0.5 * (p_ab + p_ba)`.

All 11 tasks and both PPI orders must validate for an official aggregate.
Otherwise `rank_eligible` is false, `score`, `reward` and `signed_score` are
null and `invalid_tasks` lists the affected tasks. Task metrics, pillars and
`diagnostic_signed_score` remain available for debugging. Single-order
diagnostics use the supplied order. Invalid or missing tasks contribute zero
only to diagnostics.

## What is here

| File | Purpose |
| --- | --- |
| `metrics.py` | The scoring implementation: `score_task(...)` computes chance-calibrated V3 task `skill` (`reward`) and symmetric PPI diagnostics; `aggregate_pillars(details)` computes the 4 equal-weight capability pillars (`Function`, `Localization`, `Structure`, `Protein interactions`), `signed_score`, and `score = clip(signed_score, 0, 1)`. |
| `score.py` | Runs both passes or scores saved predictions against labeled examples. |

`metrics.py` is kept **byte-identical** with `tests/metrics.py`, which the
trusted grader imports; a unit test enforces it. That is the whole point: the
metric you optimize against is the metric you are graded on, so there is no gap
to be surprised by at replay time.

## Using it during training, not just at the end

`starter/train.py` imports `metrics.py` directly, evaluates both PPI orientations
on `tune` periodically, and selects checkpoints using `metrics.aggregate_pillars`.
Model selection is part of what the contract asks a submission to document, and
doing it against the real four-pillar chance-calibrated metric avoids selecting
on a proxy loss that ignores class imbalance or pillar balance.

## What you cannot evaluate here

`fit` and `tune` are labeled and yours to use. The held-out eval split is not
mounted in this container: its inputs and labels live only in the verifier and
grader environments. Scores on `tune` are therefore an estimate, and `tune` is
small for some tasks — `yeast_ppi` has 95 rows and `ppi_affinity` 203 — so treat single-task movements on those as noisy and prefer the four-pillar
aggregate when deciding what to keep. Note also that `SEQ_K["fold"] = 136` is
calibrated to the 136 observed fold classes in `test_fold_holdout`.
