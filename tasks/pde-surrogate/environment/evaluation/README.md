# Validation and evaluation

A researcher requests validation from the agent workspace:

```bash
python /workspace/evaluation/request_feedback.py /workspace/submission
```

The client prints a ticket. Read `/workspace/feedback/responses/<ticket>.json` for status, the rounded official reward and remaining quota. Each run can evaluate five distinct packages. An identical package receives its cached result. Successful feedback requires a complete forecast and exact replay.

The [operator setup](../data/MATERIALIZE.md#validation-broker) mounts validation separately from the held-out test. Both use the scoring rule in the [task README](../../README.md#evaluation). The operator report contains errors, replay results and the per-PDE and subset breakdowns.
