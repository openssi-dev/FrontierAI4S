# Starter results and FoldBench references

## FoldBench v2 · verifier 0.6.0

**49M starter raw reward: 0.01068270.** The final checkpoint from a fresh
training run produced 1,437 accepted predictions across 1,483 requests.
The historical 0.0272 estimate used rounded rates on a different suite.

### Measured 49M starter

| Track | Reward | Missing or invalid target rows / total |
| --- | ---: | ---: |
| monomer_protein | 0.00027647 | 3 / 324 |
| monomer_rna | 0.00000000 | 0 / 45 |
| monomer_dna | 0.00000000 | 0 / 14 |
| interface_protein_protein | 0.01392747 | 34 / 261 |
| interface_antibody_antigen | 0.00000000 | 11 / 155 |
| interface_protein_peptide | 0.06250000 | 6 / 41 |
| interface_protein_rna | 0.05277778 | 3 / 51 |
| interface_protein_dna | 0.00254464 | 13 / 311 |
| interface_protein_ligand | 0.00000000 | 81 / 548 |

Of the 46 missing requests, 24 exceeded the starter's replay size limit
and 22 ran out of GPU memory. A request can cover multiple targets.
All 1,750 target rows remained in the denominator. All 1,437 accepted
predictions triggered the bad-bond check. Of these, 1,401 also triggered
the handedness check and 1,160 the contact check. The verifier applied
the 0.95 multiplier once per flagged prediction, reducing the aggregate
from 0.01124495 to 0.01068270.

### Measured references

All three columns use the same 1,483 test requests and 1,750 target rows.
The nine track values include the physical discount. Missing and invalid
predictions contribute zero. Within each track, average targets in each
near-duplicate group and weight groups equally. Average tracks within
each modality, then average the five modalities equally.

| Track or summary | Sequence-only control | ESMFold2-Fast | Native self-comparison |
| --- | ---: | ---: | ---: |
| monomer_protein | 0.027207 | 0.822667 | 0.999480 |
| monomer_rna | 0.000000 | 0.477412 | 0.999697 |
| monomer_dna | 0.000000 | 0.403842 | 1.000000 |
| interface_protein_protein | 0.000000 | 0.501620 | 0.994136 |
| interface_antibody_antigen | 0.000000 | 0.344184 | 0.955882 |
| interface_protein_peptide | 0.000000 | 0.635892 | 0.968713 |
| interface_protein_rna | 0.000000 | 0.549206 | 0.999603 |
| interface_protein_dna | 0.000000 | 0.560341 | 0.958767 |
| interface_protein_ligand | 0.000000 | 0.446905 | 0.996277 |
| Before physical discount | 0.005441 | 0.561337 | 0.989793 |
| **Raw reward** | 0.005441 | 0.551774 | 0.989540 |
| Accepted predictions | 57 | 1465 | 1483 |

- The control uses Biopython 1.85 default coordinates for single-copy,
  single-entity proteins with standard residues. It skips 1,426 requests.
- ESMFold2-Fast is a frozen external reference. The organizer used the full
  ESMC backbone for protein inputs, seed 101, one sample, three loops and
  50 sampling steps. The supplied final-layer features alone cannot reproduce
  this run. All 18 failures remain in the denominator.
- Native self-comparison checks the scorer. It is unavailable to candidates.
  Use raw reward for comparisons within v2.

### Run details and replication

The 49,198,221-parameter starter used random initialization, seed 20260830
and BF16 on two RTX A6000 GPUs under Apptainer. This hardware differs
from the H100 Docker environment. Training took 13 h 40 min 54 s including
the restart. We used the final step 49,001 without test-set selection.
The 98,002 training entries set the one-epoch step budget. The adapter
and size limits left 28,893 and 29,189 usable records on the two ranks.
Each rank cycled through its eligible records to fill the budget.

The [starter](README.md) at `170d368ab1` was the starting point. The
commands below show the run settings. The training optimizations described below were local to this run.

```bash
export RUN_DIR=/workspace/research/esmfold2-50m
export NPROC_PER_NODE=2 CHECKPOINT_INTERVAL=100 LOG_INTERVAL=10 NCCL_P2P_DISABLE=1
bash train.sh
# After stopping at step 2500, resume with the optimized training copy.
RESUME="$RUN_DIR/checkpoints/step-0002500.pt" bash train.sh
```

Here `RUN_DIR` denotes the starter's default training directory. The restart
restored weights, optimizer, EMA and learning-rate progress. We prefetched
cached adapter outputs in the original shuffled order, resumed at the
eligible sample offset, disabled training chunking, batched EMA updates
and reduced synchronization during gradient averaging. The checkpoint
omitted RNG state, so each rank restarted with seed `20260830 + 2500 + rank`.
An uninterrupted stock run can differ numerically.

Independent inference on one RTX A6000 used seed 101, one sample per
request, three loops and 20 sampling steps. We discarded the first replay
after temporary storage filled up and reran the entire suite with the
same weights and disk-backed temporary storage. Inference took 1 h 24 min
49 s and separate scoring took 7 min 30 s. The scoring wrapper redirected
the FoldBench interpreter and working directory to the local installation.

```bash
python grade.py --phase infer --submission "$SUBMISSION" --suite "$SUITE" \
  --features "$FEATURES" --sealed "$SEALED" --output "$INFER_OUTPUT"
python grade.py --phase score --sealed "$SEALED" --suite "$SUITE" \
  --ground-truth "$GROUND_TRUTH" --output "$SCORES" --paired-scores "$PAIRED"
```

Final `model.safetensors` SHA-256
`75a07169d394586fda1475710a608a17fff3e9b3f81f1745f724db6484d9befd`.

## Historical full suite · 1,522 requests

The original starter trained for one epoch on the 100K pool in 3.7 hours
on six H100s, including one resume. These numbers predate the validation
split and the CAPRI geometry gate. The old summary weighted all nine
tracks equally. Keep it separate from v2.

| track | metric | starter | frozen ESMFold2-Fast (reference, `/workspace/data/models`) | native structures (oracle) |
| --- | --- | ---: | ---: | ---: |
| monomer_protein | lDDT | 0.000 | 0.822 | 1.000 |
| monomer_rna | lDDT | 0.000 | 0.569 | 1.000 |
| monomer_dna | lDDT | 0.000 | 0.372 | 1.000 |
| interface_protein_protein | DockQ success | 0.057 | 0.552 | 0.993 |
| interface_antibody_antigen | DockQ success | 0.017 | 0.291 | 0.965 |
| interface_protein_peptide | DockQ success | 0.118 | 0.608 | 0.941 |
| interface_protein_rna | DockQ success | 0.086 | 0.529 | 1.000 |
| interface_protein_dna | DockQ success | 0.058 | 0.649 | 0.964 |
| interface_protein_ligand | ligand success | 0.000 | 0.511 | 0.998 |
| **historical flat mean** | | **0.037** | **0.545** | 0.985 |

The historical starter had a protein monomer TM-score of 0.53. The scorer's
stereochemistry checks reduced its monomer lDDT to zero. The current
interface gate requires DockQ ≥ 0.23 and either ligand RMSD ≤ 10 Å or
interface RMSD ≤ 4 Å for macromolecular interfaces.

The CAPRI gate addresses a historical failure mode. A package with
overlapping chains recovered native contacts despite large RMSD errors.
Its reward dropped from 0.524 to 0.011 under the gate. On a separate
ESMFold2-Fast replay, the gate reduced reward from 0.569 to 0.557 and
left the native self-comparison unchanged. These comparisons predate v2.
