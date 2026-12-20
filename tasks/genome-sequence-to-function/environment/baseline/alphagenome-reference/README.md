# Full-resolution AlphaGenome starter

`full_model.py` uses [the PyTorch port](https://github.com/genomicsxai/alphagenome-pytorch/tree/a6e4f9fabb449425ae39e9ed2563acf98d8d2717)
of [AlphaGenome v1](https://github.com/google-deepmind/alphagenome_research/tree/9c85e520a8482fcf66a43170c72cd40b8de00c68/src/alphagenome_research/v1/model).
The development image includes that revision. For a local run, put its checkout's
`src` directory on `PYTHONPATH`. Run these commands in this directory with DATA pointing
at the materialized release and RUN pointing at a new output directory.

```bash
python train_full.py "$DATA" "$RUN"
python predict.py "$DATA" "$RUN/valid" --split valid --checkpoint "$RUN/latest.pt"
python perturb.py "$DATA" "$RUN/valid" --checkpoint "$RUN/latest.pt" \
    --queries "$DATA/variant_evals/valid/public/perturbations.parquet"
python ../../evaluation/score.py --split valid --labels "$DATA" \
    --predictions "$RUN/valid/predictions.zarr" --perturbations "$RUN/valid/perturbations.zarr" \
    --output "$RUN/valid"
bash package.sh "$RUN/latest.pt" "$RUN/package"
```

The 450,452,613-parameter model uses seven encoder reductions, 8,192 tokens of width
1,536, nine transformer blocks with five pair updates and seven skip-connected decoder
stages down to 1 bp. Training restores RMS batch statistics with detached second
moments and 0.9 EMA decay, and initializes decoder residual scales to 0.1.

The release provides human targets at 128 bp for the seven dense families. Only
the supervised channels and resolutions enter the loss. The five-class site head
provides four marginal logits for the submission. Usage and junction heads read
1 bp features at selected positions. The loss uses the benchmark's transformed
targets and a site positive weight of 100. These choices adapt the training recipe
to the release. One pass uses batch size one and AdamW with 250 warmup steps.
Rerun with the same arguments to resume from the latest atomic checkpoint.

### Continue on six GPUs

The checkpoint's `step` counts windows consumed. Each DDP rank processes a separate
window. The six gradients are averaged for one AdamW update. A partial final batch
uses only the remaining windows. With the same seed, the resumed order continues
from the exact saved offset, even when the world size changes.

```bash
python -m torch.distributed.run --standalone --nproc-per-node=6 train_full.py "$DATA" "$NEW_RUN" \
    --resume "$RUN/latest.pt" --cache-encoder --save-every 250 --validate-every 500 \
    --decay-from 19000
```

To reproduce the switch, run `python train_full.py "$DATA" "$RUN" --steps 19000` first.
This example switches at window 19,000 and uses cosine decay from 0.0001 to 0.00001.
A checkpoint already in NEW_RUN takes precedence on restart. Caching the encoder
reduces backward recomputation at the cost of higher peak memory. The development
probe runs at resume, every 500 optimizer updates and at completion. It reports
teacher-forced loss and micro recall over the top 512 sites per channel in the center
of 24 fixed validation windows. Use the full prediction and scoring commands for
the official metrics.

## Historical compact starter (V4)

An AlphaGenome-style reference model with its complete training, inference and packaging code,
trained on the full train split with every GPU. Its compact architecture uses:
- a convolutional DNA encoder from 1 bp down to 1,024-bp tokens;
- a transformer over the 1,024 tokens;
- a decoder back to 128-bp bins and base resolution;
- heads for the seven dense families, splice sites, splice usage, junctions (low-rank
  donor × acceptor) and contact maps.

The baseline is the 215M configuration (`reference_large.yaml`); its scores are in
[RESULTS.md](RESULTS.md). The 13.2M default configuration was not trained at full scale.

| config | parameters | width / depth | single-H100 step |
|---|---:|---|---:|
| `alphagenome_50m.yaml` | 13.2M | the code's default | 0.05 s |
| `reference_large.yaml` | 215.3M | encoder 96 (+96 per level), trunk 1,024 × 16 blocks, 16 heads, head 768 | 0.10 s |

None of these choices is a task constraint: architecture, scale, objective, data use and schedule
are open.

## Files

| file | role |
|---|---|
| `reference/alphagenome_50m/` | model (`model.py`, `layers.py`), data loader with 8-bit target decoding (`dataset.py`), training and streaming validation (`train_eval.py`), configurations, unit tests |
| `reference/alphagenome_50m/run_ddp.sh` | multi-GPU training on the full train split, then validation scoring |
| `predict.py`, `infer.sh` | track predictions (`predictions.zarr`) with sparse splice usage and junctions |
| `perturb.py`, `perturb.sh` | A/B outputs (float32) for every row of a perturbation table |
| `package.sh` | a self-contained package from a checkpoint: this code plus `last.pt` |
| `publish.sh` | atomic swap of a package into `/workspace/submission` |

The predictor reads only DNA and the public manifests. It picks splice sites from its own
splice-site logits, writes usage at up to 4,096 of them, and junctions for the highest-scoring
16,384 (strand, donor, acceptor) pairs.

## Train, score and publish

One example per GPU per step; the cosine schedule spans the requested epochs. With eight GPUs the
large configuration runs at about 0.21 s per step, about 18 min per epoch over 41,020 intervals:

```bash
B=/workspace/baseline/alphagenome-reference; W=/workspace/research/large
cd $B
# train (8 GPUs, 12 loader workers each), then score validation with the verifier's scorer
bash reference/alphagenome_50m/run_ddp.sh /workspace/data $W reference/alphagenome_50m/reference_large.yaml 14 8 12
cat $W/valid-score/report.json

# development variant split: answer its queries and score them
python $B/perturb.py /workspace/data $W/valid-variants --checkpoint $W/last.pt \
  --queries /workspace/data/variant_evals/valid/public/perturbations.parquet
python /workspace/evaluation/score_variants.py --perturbations $W/valid-variants/perturbations.zarr \
  --labels /workspace/data/variant_evals/valid --output $W/valid-variant-score

# package and publish atomically
bash $B/package.sh $W/last.pt $W/package
bash $B/publish.sh $W/package /workspace/submission
```

`run_ddp.sh` writes `progress.pt` every 2,000 steps; pass `--resume` to `train_eval.py` to continue
after an interruption. Unit tests: `cd $B && python -m pytest reference/alphagenome_50m/tests`.
