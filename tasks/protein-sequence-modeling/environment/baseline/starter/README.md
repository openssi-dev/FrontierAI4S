# Starter baseline

The primary baseline is ESM-2 8M trained from random initialization with seed 0. See [results and reproduction instructions](RESULTS.md). The 35M comparison uses external weights and is ineligible for ranking.

The revised starter uses three scalar fitness heads on the shared encoder. `train.py` pretrains an ESM-2 encoder on the
UniRef50 corpus, fine-tunes it jointly across all eleven tasks, selects a
checkpoint on the labeled `tune` split, and writes a package that satisfies
`/workspace/contract.md`. It is deliberately plain — the point is that
the tedious parts already work, so research can start from something that runs.

```bash
# Short training budgets. Final tune evaluation runs over the complete split.
python3 train.py --data /workspace/data --out /workspace/research/try \
    --pretrain-hours 0.05 --finetune-hours 0.05 --corpus-limit 20000

# the single-GPU time-based recipe, then publish it: publish.py checks the package the way the verifier
# will and swaps it into /workspace/submission with one rename
python3 train.py --data /workspace/data --out /workspace/research/seed-0/submission \
    --model esm2_t6_8M --pretrain-hours 8 --finetune-hours 3
python3 publish.py /workspace/research/seed-0/submission --to /workspace/submission

# a second seed of the same recipe (default --seed 0; recorded in the package)
python3 train.py --data /workspace/data --out /workspace/research/seed-1/submission \
    --model esm2_t6_8M --pretrain-hours 8 --finetune-hours 3 --seed 1
```

## Reproducing the revised baseline

The revised baseline uses one seed across three RTX A6000 GPUs and the
[fixed token and update budgets](RESULTS.md) from the historical 8M run.
The original single-GPU time-based commands above remain available. With the
fixed budgets, a single GPU can also run `python3 train.py` with the same flags.
The distributed command requires a separate three-GPU compute profile.

The ranks draw the same global batch and split examples across devices.
The pretraining batch budget stays at 32,768 tokens. Fine-tuning splits 32
examples into 11, 11 and 10. Gradients are summed and divided by the total
number of supervised targets before clipping. Validation distributes entire
batches and combines predictions before computing the metrics. Only rank zero
writes checkpoints and exports the selected model.

## Human PPI compute

HIPPIE increases the number of fit pairs from 35,669 to 171,565. Unchanged
square-root sampling raises this task's expected share of fine-tuning steps
from 10.15% to 19.85%. Its score still has weight 1/12. Each tune evaluation
now processes 20,605 pairs twice. The 1,024-token limit includes two special
tokens per chain. At least one chain exceeds 1,022 residues in 26,447 fit,
5,030 tune and 5,260 balanced test pairs. Both prediction and training keep
the same prefix. Consider this truncation when interpreting scores.

## What is here

| File | Purpose |
| --- | --- |
| `esm2.py` | The ESM-2 architecture — rotary position embeddings, pre-LN blocks, tied LM head, the ESM alphabet, and the published size ladder in `CONFIGS`. Run it directly to print parameter counts. |
| `train.py` | MLM pretraining, joint multi-task fine-tuning, `tune`-split model selection, and packaging. |
| `predict.py` | Inference for a trained package; copied into the submission by `train.py`. |
| `publish.py` | Atomically swap a candidate into `/workspace/submission`, after checking it the way the verifier will. |
| `../trivial/` | A fixed-statistic predictor that trains nothing: the output-format demo and the control to beat (a separate baseline). |

Available sizes (`--model`), backbone parameters excluding heads:

| name | layers | dim | backbone | 1-GPU throughput | one epoch |
| --- | --- | --- | --- | --- | --- |
| `esm2_t6_8M` | 6 | 320 | 7.41M | 495K tok/s | 5.6 h |
| `esm2_t12_35M` | 12 | 480 | 33.27M | 198K tok/s | 14.0 h |
| `esm2_t30_150M` | 30 | 640 | 147.73M | 68K tok/s | 41.0 h |
| `esm2_t33_650M` | 33 | 1280 | 649.40M | — | — |

Throughput measured on one A100-80GB with the default token budget.

## Resuming time-based experiments

A research loop should not repay for pretraining every time it wants to try a
different downstream recipe. `--checkpoint-dir` writes resumable checkpoints
(model, optimizer, elapsed budget, step, tokens seen); `--resume` continues from
one, detecting from the checkpoint whether it was mid-pretrain or mid-fine-tune.

```bash
# spend the pretraining budget once, keeping checkpoints
python3 train.py --data /workspace/data --out /workspace/research/run-1/submission \
    --checkpoint-dir /workspace/research/run-1/ck --pretrain-hours 8 --finetune-hours 3

# reuse that encoder for a different fine-tuning recipe, no pretraining repeat
python3 train.py --data /workspace/data --out /workspace/research/run-2/submission \
    --resume /workspace/research/run-1/ck/pretrain.pt --skip-pretrain \
    --checkpoint-dir /workspace/research/run-2/ck --finetune-hours 3

# continue a run that was interrupted
python3 train.py --data /workspace/data --out /workspace/research/run-1/submission \
    --resume /workspace/research/run-1/ck/pretrain.pt \
    --checkpoint-dir /workspace/research/run-1/ck --pretrain-hours 8 --finetune-hours 3
```

Both phases always leave a checkpoint when they end, not only on the periodic
cadence, so a cleanly finished pretraining run is always reusable. Checkpoints
are written atomically — a preempted job never leaves one that looks loadable
and is not.

Resuming a checkpoint from a *different* architecture is allowed and reports
what happened rather than failing: tensors whose shapes match are transferred,
the rest stay at their initialization, and optimizer state is dropped because
its momentum means nothing for different parameters.

The learning-rate schedule uses the same units as the stopping condition.
In time-based runs, both phases use elapsed time. In fixed-work runs, pretraining
uses non-padding tokens and fine-tuning uses updates. Validation does not
advance either counter. To continue a fixed-work run, append
`--resume "$RUN/checkpoints/pretrain.pt"` to the original training command.
Use the same seed, corpus, batching, device type, architecture and total targets.
This restores pretraining weights, optimizer, token count, batch position and
mask RNG. For older checkpoints the trainer reconstructs the mask stream by
repeating the random draws. GPU kernel changes can affect numerical results.
Fixed-work mode does not support fine-tuning checkpoints or `--skip-pretrain`.

## Publishing in a running loop

The submission directory is read at unpredictable times while training
continues, so never copy a candidate into it file by file — a verifier reading
mid-copy would see weights without code, or the reverse.

```bash
python3 publish.py /workspace/research/run-17/submission --check  # validate only
python3 publish.py /workspace/research/run-17/submission          # atomic swap
```

It rejects packages the verifier would reject (missing `infer.sh` or
`README.md`, symlinks escaping the package, or an experiment archive rather
than a single candidate), and also rejects training *state* that has no role in
replay — `optimizer.pt`, `pretrain.pt`, `finetune.pt` belong under
`/workspace/research`. Training *provenance* is kept: `training_history.json`
is a few KB and records the model-selection trace the contract asks you to
document. It then stages and renames in a single step.

## Things worth knowing before you tune

**Batch by tokens, not by sequences.** Over this length distribution (mean 265,
p99 1659) a fixed 64-sequence batch pads to its longest member and wastes 3.4×
of the compute. `build_batches` sorts by length and fills a token budget
instead, which measured 4× faster end to end. ESM-2 does the same.

**The token budget is already near its useful ceiling.** Raising
`--token-budget` from 32,768 to 524,288 grows peak memory from 2.9 GB to
44.8 GB but throughput only from 493K to 568K tok/s — 16× the batch for 15%
more speed, saturating around 65,536. At 8M scale the GPU is compute-bound, not
occupancy-bound, so spend tuning effort elsewhere. Larger models shift this
tradeoff.

**You cannot exhaust the corpus, and you do not need to.** Pretraining samples
minibatches; an incomplete pass over a large corpus is better than repeated
passes over a small one. The real decision is how to split the budget between
pretraining and supervised training, and at what model size — measure it.

**Model selection is part of the contract.** `train.py` scores `tune`
periodically with the grader's own `metrics.py` and keeps the best checkpoint.
If you change the training loop, keep an explicit selection policy and document
it in the submission README.

## Limitations of the starter

One training run per `--seed`, no ensembling, no hyper-parameter search, no gradient accumulation. Sequences are truncated to 1024 tokens and
`secondary_structure` predictions beyond that are filled with a uniform score
vector — which is a real accuracy loss on long chains and an obvious thing to
improve. The heads are minimal MLPs over a mean-pooled representation; pair
tasks simply concatenate two pooled sequences, which throws away any
cross-sequence attention.
