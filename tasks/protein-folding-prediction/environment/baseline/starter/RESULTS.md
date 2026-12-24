# Starter results and FoldBench references

## FoldBench v2 · verifier 0.6.0

**49M starter is pending evaluation.** The 49,198,221-parameter starter has
no measured v2 test reward or per-track results. The historical checkpoint
was unavailable for replay. A parameter audit and a single validation
prediction with random weights verified the package path only.

The historical estimate of 0.0272 applies the five modality weights to
rounded rates from the old suite. It cannot account for the new split,
CAPRI gate, near-duplicate groups or physical discount. Leave the starter
score unset until a trained package completes independent replay.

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

### Measuring the 49M starter

In a fresh development workspace, follow the [starter instructions](README.md).
For a new default run on one GPU, leave `MAX_STEPS` and `RESUME` unset.

```bash
cd /workspace/baseline/starter
python -m esmfold2_50m.audit
NPROC_PER_NODE=1 ./train.sh
```

The trainer defaults to seed 20260830 and publishes to `/workspace/submission`.
Use only validation data for model selection. Record the actual GPU, elapsed
time, training steps and selected checkpoint. Run the independent verifier
with seed 101 and one sample per request. Report all nine scores, accepted
requests and raw reward from the same replay.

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
