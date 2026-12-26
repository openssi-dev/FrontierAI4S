# Revised suite · ESM-2 8M starter

**Raw held-out score 0.37791659** across 1,179,756 examples. One shared
`esm2_t6_8M` model started from random weights with seed 0. It trained on
the supplied exact-filtered UniRef50 subset and all eleven fit splits.
The [pretrained 35M result](../../../README.md#external-pretrained-comparison)
of 0.32697709 uses external weights and is ineligible for ranking.

## Held-out results

| Task | Examples | Metric | Value | Skill |
| --- | ---: | --- | ---: | ---: |
| proteingym_zero_shot | 841,920 | Spearman | 0.14048793 | 0.14048793 |
| proteingym_supervised | 68,120 | Spearman | 0.25208370 | 0.25208370 |
| flip2 | 240,992 | Spearman | 0.39913204 | 0.39913204 |
| solubility | 1,999 | Balanced accuracy | 0.67639139 | 0.35278278 |
| subcellular_localization | 2,773 | Balanced accuracy | 0.57219031 | 0.52465590 |
| binary_localization | 1,749 | Balanced accuracy | 0.90092687 | 0.80185375 |
| fold | 718 | Balanced accuracy | 0.13239407 | 0.12596736 |
| secondary_structure | 513 | Residue accuracy | 0.71727376 | 0.50342587 |
| yeast_ppi | 394 | Balanced accuracy | 0.63439803 | 0.26879607 |
| human_ppi | 20,252 | Balanced accuracy | 0.56728993 | 0.13457986 |
| ppi_affinity | 326 | RMSE | 2.03675380 | 0.33940395 |

Each pillar averages its tasks' skills. The raw score averages Function
(0.28612162), Localization (0.66325483), Structure (0.31469661) and
Protein interactions (0.24759329). Both PPI classifiers use predictions
from both input orders. All 11 tasks passed the grader's eligibility checks.

## Training and selection

Pretraining finished at 445,068 updates and 14,494,975,623 non-padding tokens.
The final batch crossed the [historical target](../../references/measured_runs.md)
by 2,683 tokens. Joint fine-tuning ran all 214,313 updates with a global batch
of 32. We evaluated all 283,526 tune examples every 2,000 updates and at the
end. Of 108 checks, **step 128,000** scored highest (0.43452998). The last
step scored 0.42075103. Only the tune-selected checkpoint went to replay.

[Sampled batch losses](reproduction/loss.csv) include the active task for
each fine-tuning sample. [Validation history](reproduction/validation.csv)
includes the aggregate and all eleven task rewards at each check.

## Runtime and compute

Python 3.11.18, PyTorch 2.6.0+cu124, CUDA 12.4, NVIDIA RTX A6000.
This fixed-work run used three GPUs for one seed. It differs from the
default single-H100 training profile. Grader eligibility checks prediction
validity and coverage. It does not certify a single-GPU training budget.

| Phase | GPUs | Wall time | GPU-hours |
| --- | ---: | ---: | ---: |
| Training through update 92,000 | 3 | 1 h 36 min 38 s | 4.83 |
| Resumed training through export | 3 | 10 h 55 min 03 s | 32.75 |
| Held-out replay and grading | 1 | 32 min 41 s | 0.54 |
| Total allocated | | 13 h 04 min 22 s | 38.13 |

End to end took 13 h 05 min 51 s including 88 seconds between training
processes and one second for publication. GPU-hours use unrounded process
durations and exclude separate exploratory runs. The training timers
recorded 7.018 h for pretraining and 5.235 h for fine-tuning with validation.
Process times also include startup, loading, batch construction and export.

## Reproduction

Use the starter directory, development data in `DATA` and an empty `RUN`
directory. The command below runs continuously with the updated trainer.

```bash
OMP_NUM_THREADS=4 python3 -m torch.distributed.run --standalone --nproc-per-node=3 \
    train.py --data "$DATA" --out "$RUN/candidate" --model esm2_t6_8M \
    --pretrain-tokens 14494972940 --finetune-steps 214313 --seed 0 \
    --checkpoint-dir "$RUN/checkpoints"
python3 publish.py "$RUN/candidate" --to "$RUN/submission"
```

The measured run started at `ba1c23b`. To reproduce the switch, stop after
the checkpoint at pretraining update 92,000 (2,996,257,439 tokens), copy
`$RUN/checkpoints/pretrain.pt` to `$RUN/resume.pt`, and repeat the training
command at `45c2a85` with `--resume "$RUN/resume.pt"` before publishing.
This retained the optimizer and token schedule and reconstructed batch and
mask positions. GPU kernel and reduction changes can affect rounding.

Replay ran natively using the verifier helpers, without a container.
For each pass the verifier checked the whole output directory. It sealed
the first predictions and the two swapped PPI files before grading.
From the task root, export `RUN`, `INPUT` (verifier input) and `LABELS`
(private grading labels) in the evaluation environment.

```bash
CUDA_VISIBLE_DEVICES=0 python3 - <<'PY'
from pathlib import Path
import os, subprocess, sys, time
sys.path.insert(0,"tests")
import main_verifier as v
root = (Path(os.environ["RUN"]) / "evaluation").resolve()
root.mkdir()
pkg=(Path(os.environ["RUN"]) / "submission").resolve()
inputs=Path(os.environ["INPUT"]).resolve()
deadline=time.monotonic()+v.common.INFERENCE_SECONDS
v.validate_submission(pkg)
v.validate_input(inputs)
def predict(src,dst):
    dst.mkdir()
    subprocess.run(["bash","infer.sh",str(src),str(dst)],cwd=pkg,timeout=v.remaining(deadline),check=True)
    v.validate_output_tree(dst)
predict(inputs,root/"first")
v.stage_swapped_ppi_input(inputs,root/"swapped")
predict(root/"swapped",root/"second")
v.remaining(deadline)
v.seal_predictions(root/"first",root/"sealed",inputs/"manifest.json",root/"second")
PY
python3 tests/grader.py --sealed "$RUN/evaluation/sealed" --labels "$LABELS" \
    --output "$RUN/evaluation/results"
```

SHA-256 digests for the resume checkpoint and exported model, respectively.

```text
09d0fff1f7932e56048579b1ce0c74e3aee42aeb3d006d1589aa3fe816a188da
a49806f8c9eae9c8f5d57499b3923646844b5cc93d8ed8f51f317bb9ebd8a7e1
```

## Historical PEER results

> Historical PEER protocol (41c4de7). These results predate the revised Function pillar.

The historical recipe (`esm2_t6_8M`, 8 h masked-language pretraining, then 3 h joint
fine-tuning, best `tune` checkpoint) was run twice, seeds 0 and 1. Each run used one H100 and took
11 h. Each package was replayed by the task's independent verifier on the held-out PEER test
splits (primary reward: the equal-weight mean of the eleven task rewards).

| task | seed 0 | seed 1 | task author's run (A100) | trivial control |
| --- | ---: | ---: | ---: | ---: |
| binary_localization | 0.9017 | 0.9097 | 0.9074 | 0.5752 |
| stability | 0.7234 | 0.7388 | 0.7333 | 0.0000 |
| subcellular_localization | 0.7440 | 0.7256 | 0.7328 | 0.2914 |
| secondary_structure | 0.6935 | 0.7021 | 0.7211 | 0.4306 |
| solubility | 0.6788 | 0.6888 | 0.6998 | 0.4997 |
| human_ppi | 0.7468 | 0.8143 | 0.6962 | 0.4979 |
| fluorescence | 0.6760 | 0.6728 | 0.6641 | 0.0000 |
| yeast_ppi | 0.6878 | 0.6954 | 0.6218 | 0.4695 |
| beta_lactamase | 0.8283 | 0.8025 | 0.5868 | 0.0000 |
| ppi_affinity | 0.4694 | 0.4892 | 0.4400 | 0.3688 |
| fold | 0.2145 | 0.2117 | 0.2019 | 0.0279 |
| **primary reward** | **0.6695** | **0.6774** | 0.6368 | 0.2874 |

The author's run predates two changes: the learning-rate schedule now follows the same clock that
ends each phase (see `/workspace/references/measured_runs.md`), and an H100 sees more tokens in the
same hours. `fold` stays far behind every other task. The weights are not shipped.
