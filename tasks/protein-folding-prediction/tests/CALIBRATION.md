# FoldBench v2 reference measurements

## What can be compared

Version 0.5 uses the [v2 data](https://huggingface.co/datasets/openssi-dev/frontierai4s-protein-folding-prediction/tree/571268f156966da975ad0453731966beb3c90225).
The primary metric is raw group-weighted reward. Keep the historical leaderboard
separate until its references can be replayed. A mean over old targets loses
the individual scores required to remove two rows, add 37 and reweight groups.

| Reference | Status |
| --- | --- |
| Native structures | All 1,483 assemblies replayed against themselves |
| ESMFold2-Fast | RNA and DNA replayed, protein-containing tracks pending |
| Trivial control | Historical aggregate only. Recover the exact generator or complete predictions |
| One-epoch 49M starter | Historical estimate only. Recover the checkpoint or label a new training run as a new baseline |
| AlphaFold 3, NovaAtom-Lite, AnewFold | Recover complete specialist predictions and freeze the track assignments before computing a composite |

Use the same v2 suite, pinned evaluator and grader for every replay. Save the
per-target export privately as described in [paired comparisons](README.md#paired-comparisons-for-benchmark-maintainers).
Check membership, missing rows and the scoring image before publishing a
reference. An absent archive does not establish a zero score. Only missing
predictions in an actual run receive zero. Leave normalized v2 scores unset.

## Native replay

Use each native mmCIF as the only prediction with seed 101, sample 0 and
ranking score 1 in the pinned FoldBench evaluator (OpenStructure 2.8.0).
Rejoin all 1,750 target rows in the verifier. Both columns below use identical
predictions and splits. The last column is an independent physical screen
counting assemblies within each track. Assemblies can occur in several tracks.

| Track | Target mean | Group mean | Missing or invalid rows | Native screen passes |
| --- | ---: | ---: | ---: | ---: |
| Protein | 0.999636 | 0.999635 | 0 | 313/324 |
| RNA | 0.999778 | 0.999697 | 0 | 45/45 |
| DNA | 1.000000 | 1.000000 | 0 | 14/14 |
| Protein–protein | 0.992337 | 0.994444 | 2 | 210/229 |
| Antibody–antigen | 0.974194 | 0.955882 | 4 | 95/103 |
| Protein–peptide | 0.951220 | 0.969298 | 2 | 34/41 |
| Protein–RNA | 1.000000 | 1.000000 | 0 | 37/39 |
| Protein–DNA | 0.961415 | 0.959635 | 12 | 176/180 |
| Protein–ligand | 0.998175 | 0.996454 | 1 | 529/544 |
| Five-modality mean | 0.990198 | 0.989793 | 21 | |

The native score is a pipeline check. It is unsuitable as an automatic
normalization anchor. Review missing interface evaluations before changing
thresholds or claiming a model has exhausted the benchmark.

## Physical calibration

Run the offline script from the task directory using Gemmi 0.7.5, NumPy and
SciPy. Use one selected mmCIF per request and the corresponding OST structure
JSON files. Missing comparisons are unmeasured. Keep per-request output private.

```sh
python environment/evaluation/calibrate.py "$DATA_ROOT" physical.json \
  --predictions "$PREDICTIONS" --scores "$OST_DETAILS"
```

For the first model and first conformer, omit waters, hydrogens and zero
occupancy atoms. Count heavy-atom pairs across label asym IDs within 1.5 Å,
including ions and ligands. Normalize by heavy-atom count. Check consecutive
intra-residue N–CA–C–O and P–O5′–C5′–C4′–C3′–O3′ bonds against 1–2 Å.
Check the signed volume at protein CA and nucleotide C4′ centers with
observed neighbors. Noncanonical stereochemistry and covalent links can
trigger flags. The coarse screen does not cover every stereocenter or bond.

Fit the upper empirical 95th percentile (higher order statistic) separately
for each rate on 74 validation natives, pooled across tracks given the small
validation counts. Require all three measurements and report missing cases
separately. The cutoffs were 0 bond outliers, 0 unexpected signs and
0.466287 short pairs per 1,000 atoms. The joint rule can reject more than
5% even on native structures. Protein–peptide loses 7/41 natives. Keep
these flags out of reward. Controlled tests cover chain omission, distorted
bonds, inverted centers and collapsed chains.

## ESMFold2-Fast nucleic acid replay

Follow [the monomer protocol](../environment/data/MONOMER_RESULTS.md).
For organizer inference only, use the pinned upstream sources, the starter
adapter on PYTHONPATH and the CCD cache. Provide a fresh output directory
and an ID file listing one request per line. Omit the ESMC option only for
requests without protein tokens. Protein replay requires full ESMC-6B
revision `45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a` outside the agent environment.

```sh
python tests/reference_fast.py "$SUITE" "$FAST_CHECKPOINT" "$CCD_CACHE" "$PREDICTIONS" \
  --ids "$REQUEST_IDS" --esmc "$ESMC_CHECKPOINT"
```

| Metric | RNA | DNA |
| --- | ---: | ---: |
| Mapped native polymer chains | 45/45 | 14/14 |
| Mean observed polymer atom coverage | 99.921% | 100% |
| Mean fixed-label intra-chain lDDT | 0.560274 | 0.545481 |
| Official group-weighted OST lDDT | 0.487232 | 0.410792 |
| Coarse bond violations / checked bonds | 0/63,515 | 0/2,845 |
| Unexpected signs / checked centers | 0/12,703 | 0/569 |
| Short interchain pairs | 90 | 40 |
| Assemblies with OST bad bonds | 34/45 | 7/14 |
| Assemblies with OST clashes | 37/45 | 11/14 |
| Joint screen passes | 27/45 | 4/14 |

Coverage matches OST-mapped chains by label sequence index and atom name,
counting only observed native polymer atoms. The diagnostic intra-chain
lDDT uses inter-residue heavy-atom pairs within 15 Å and absolute error
thresholds of 0.5, 1, 2 and 4 Å. Missing pairs contribute zero. This fixed-label
diagnostic omits OST remapping and stereochemical filtering. OST uses more
detailed chemistry than the coarse screen. A high coverage fraction alone
cannot establish physical validity. The nucleic acid modality scored 0.449012.
At fixed expanded membership, group weighting changed it by −0.006190.
