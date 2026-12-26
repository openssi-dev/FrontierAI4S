# References

The measured runs predate the revised Function tasks. The model specifications use the current task names.

## Recommended starting point

`/workspace/baseline/starter/train.py` is runnable and produces a contract-compliant
package end to end: masked-language pretraining on the provided UniRef50
corpus, joint fine-tuning across all eleven tasks, model selection on the
labeled `tune` split against the grader's own metric, and packaging. The
architecture in `starter/esm2.py` is the published ESM-2 design — rotary
position embeddings, pre-LN blocks, tied LM head, the ESM alphabet — with the
released size ladder (`esm2_t6_8M` through `esm2_t33_650M`) available via
`--model`.

Nothing about it is privileged. Replace any part of it.

## Measured runs

[measured_runs.md](measured_runs.md) records what has actually been trained and scored
under this task's budget, with the provenance needed to reproduce or beat it:
configuration, tokens seen, throughput, wall clock, model-selection trace, and
per-task rewards on the held-out split.

## What is deliberately absent

No pretrained protein weights, no ESM/ProtT5/Ankh checkpoints, and no
embeddings computed by another model are supplied, because the contract forbids
them. Every learned parameter in a submission must originate from random
initialization in the session. `esm2.py` is an *architecture*, not a
checkpoint — building an ESM-2-shaped model is allowed and expected; loading
Meta's released ESM-2 weights is not.
