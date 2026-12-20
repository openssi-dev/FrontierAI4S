# Full-resolution AlphaGenome starter

See [results and compute](RESULTS.md) and the [prediction contract](../../contract.md).

`model.py` uses [the PyTorch port](https://github.com/genomicsxai/alphagenome-pytorch/tree/a6e4f9fabb449425ae39e9ed2563acf98d8d2717)
of [AlphaGenome v1](https://github.com/google-deepmind/alphagenome_research/tree/9c85e520a8482fcf66a43170c72cd40b8de00c68/src/alphagenome_research/v1/model).
The development image includes that revision. For a local run, put its checkout's
`src` directory on `PYTHONPATH`. Run these commands in this directory with DATA pointing
at the materialized release and RUN pointing at a new output directory.

```bash
python train.py "$DATA" "$RUN"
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
python -m torch.distributed.run --standalone --nproc-per-node=6 train.py "$DATA" "$NEW_RUN" \
    --resume "$RUN/latest.pt" --cache-encoder --save-every 250 --validate-every 500 \
    --decay-from 19000
```

To reproduce the switch, run `python train.py "$DATA" "$RUN" --steps 19000` first.
This example switches at window 19,000 and uses cosine decay from 0.0001 to 0.00001.
A checkpoint already in NEW_RUN takes precedence on restart. Caching the encoder
reduces backward recomputation at the cost of higher peak memory. The development
probe runs at resume, every 500 optimizer updates and at completion. It reports
teacher-forced loss and micro recall over the top 512 sites per channel in the center
of 24 fixed validation windows. Use the full prediction and scoring commands for
the official metrics.

For a two-stage run, use `$NEW_RUN/latest.pt` when predicting and packaging.
The reported run used H200s. The single-H100 verifier budget remains unverified.

## Files and checkpoints

| File | Purpose |
| --- | --- |
| `model.py` | AlphaGenome, supervised heads and strict weight loading |
| `dataset.py` | DNA and target reader, including 8-bit training targets |
| `losses.py`, `train.py` | Supervised losses, training and distributed resume |
| `prediction_contract.py` | Public output shapes and sparse limits |
| `predict.py`, `infer.sh` | Tracks with up to 4,096 usage sites and 16,384 junction pairs |
| `perturb.py`, `perturb.sh` | Float32 paired outputs for the requested regions |
| `package.sh`, `publish.sh` | Export inference code and weights, then publish a complete package |

Inference accepts both training checkpoints (`latest.pt`) and exported weights
(`last.pt`) tagged `alphagenome-full`. Resume requires the training checkpoint,
including optimizer and RNG state. The prediction schema stays at v4 under V5 scoring.

Run `python -m pytest tests` for the starter checks. Before publishing, complete
the package README with the training provenance, compute, results and limitations.
Use `bash publish.sh "$RUN/package" /workspace/submission` to install it.

To check an existing checkpoint against an exported package on CPU, run
`STARTER_CHECKPOINT="$RUN/latest.pt" STARTER_EXPORT="$RUN/package/last.pt" python -m pytest tests/test_checkpoint.py`.
The test compares every parameter and persistent buffer. It skips the weight comparison
when the files are unspecified.
