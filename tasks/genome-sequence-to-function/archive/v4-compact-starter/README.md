# Archived compact starter and V4 reference points

The 215.3M model used a 1,024 bp trunk. Its decoder repeated each trunk feature
eight times. V5 changed the splice-site and enhancer metrics, so V4 aggregate
scores cannot be used to calibrate V5.

| Model | V4 raw test score (rounded) |
| --- | ---: |
| Trivial control | 0.000 |
| Compact starter | 0.212 |
| AlphaGenome Fold 0 with CADD on two TraitGym panels | 0.676 |

See [per-task V4 results](RESULTS.md) and the [historical source and configuration](https://github.com/openssi-dev/FrontierAI4S/tree/7187177e4517d56b430f53535f8c0d8e9420007c/tasks/genome-sequence-to-function/environment/baseline/alphagenome-reference).
The compact model requires the historical code to load its checkpoint.

Run:
- the linked historical recipe, `reference_large.yaml`, seed 17;
- 8× H100 80 GB, 2026-10-01;
- 71,792 steps (14 epochs) in 4 h 9 min.

The checkpoint is `last.pt`, sha256 `5388434c…77ee`, 215,286,020 parameters.

| file | content |
| --- | --- |
| `train_log.jsonl` | `train_start`, one `train_step` every 200 steps (loss, gradient norm, learning rate, elapsed seconds), `train_complete` |
| `model_manifest.json` | the checkpoint's configuration and digest |
| `validation_tracks.json` | `evaluation/score.py` on all 200 validation intervals: per family, the Pearson of every track, the values per track and the missing-prediction ratio |
| `validation_variants.json` | `score_variants.py` on the development variant split: per evaluation, the rows, the metric, the model's score and the anchors |

The test numbers in `RESULTS.md` come from the verifier; no test predictions are included.
