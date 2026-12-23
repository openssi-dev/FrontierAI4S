> Historical results for PEER Human PPI before #18. The HIPPIE split requires a new audit.

# UniRef50 overlap audit for the revised Function pillar

On 39,724,282 eligible UniRef50 records, the current MMseqs2 policy removed
48,563 (0.1223%). Exact removal dropped 2,821 (0.0071%). The two removal
sets shared 2,820 records. The current search missed one exact match in
subcellular localization. Exact removal alone left 45,743 records with a
reported MMseqs2 hit. A separate full-string scan of the final FASTA confirmed the residual exact match.
This audit measures overlap. Training effects remain untested.

| Policy | Removed | Retained | Remaining exact IDs | Remaining MMseqs2 IDs |
| --- | ---: | ---: | ---: | ---: |
| Unfiltered | 0 | 39,724,282 | 2,821 | 48,563 |
| Exact sequence | 2,821 | 39,721,461 | 0 | 45,743 |
| Identity 50% (default) | 48,563 | 39,675,719 | 1 | 0 |

## Overlap by task

Eval counts unique held-out sequence strings. Exact and MM count distinct
UniRef50 IDs with at least one full-string match or reported MMseqs2 hit,
respectively. MM eval counts distinct evaluation sequences hit. The first
three match columns use the unfiltered pool. The next two apply exact
removal. The last counts exact matches remaining after the default policy.
Every task has zero remaining exact hits under exact removal and zero
remaining reported MM hits under the default policy by construction.

| Task | Eval | Exact | MM | MM eval | MM after exact | MM eval after exact | Exact after MM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `binary_localization` | 1,746 | 1,217 | 13,732 | 1,627 | 12,498 | 1,343 | 0 |
| `flip2` | 240,992 | 0 | 298 | 9,900 | 298 | 9,900 | 0 |
| `fold` | 718 | 25 | 3,501 | 442 | 3,470 | 433 | 0 |
| `human_ppi` | 227 | 172 | 3,416 | 216 | 3,238 | 214 | 0 |
| `ppi_affinity` | 343 | 1 | 376 | 290 | 374 | 289 | 0 |
| `proteingym_supervised` | 57,123 | 3 | 2,365 | 28,629 | 2,359 | 28,545 | 0 |
| `proteingym_zero_shot` | 830,545 | 3 | 533 | 22,990 | 529 | 22,661 | 0 |
| `secondary_structure` | 434 | 55 | 8,434 | 382 | 8,368 | 377 | 0 |
| `solubility` | 1,999 | 302 | 8,943 | 1,700 | 8,624 | 1,568 | 0 |
| `subcellular_localization` | 2,768 | 1,992 | 21,000 | 2,561 | 19,002 | 2,063 | 1 |
| `yeast_ppi` | 373 | 298 | 2,775 | 347 | 2,473 | 241 | 0 |

Both chains of every held-out pair are included. A candidate can match
several tasks. Global removals count each ID once. The search uses one
combined target database with the existing 300-candidate prefilter cap.
These are observed hits from a heuristic search. Dense variant panels can
saturate that cap, so the MM eval counts are lower bounds on coverage.
The independent exact scan has no hit cap.

## Reproduction and scope

- Code revision `453a0541e418e68364a6ed695f7ae2fdee1e9404`. The revised
  [split fingerprints](fitness-splits.json) cover all three new tasks.
  The eight retained tasks reproduced their old scores on fixed predictions.
  Solubility and binary localization used the pinned Parquet mirror with
  matching counts. Original LMDB row equivalence remains unverified.
- Audit snapshot UniRef50 2026_04 (4 November 2026), SHA-256
  `ddaae384703787f405e3ef8cad9723eb3ed2757617452cd0a71417c6b369288f`. The live release had advanced.
  This run used explicit `--allow-drift` for all three policies. The benchmark
  still pins 2026_03. Recompute before comparing to a different release.
- Of 41,243,524 input records, 1,519,242 fell outside 30–1,024 residues.
  No subsampling. All policies use the same 1,160,698 evaluation sequence
  occurrences and the same candidate set. Only the default corpus was written.
- MMseqs2 `32b48e93affa7df07b0c4331cff06cac1741716e`, 96 CPU threads,
  16 h 26 min wall time including FASTA preparation and filtering. The search
  required 50% identity and 80% bidirectional coverage. No GPU training.
- Output FASTA SHA-256 `c28353eb53e928de1a488820f2200a385342a9cb24b11ee09894370bf9c614b3`.
  [Machine-readable results](uniref50-audit.json) include both criteria for
  every policy and task, search parameters and verifier manifest hash.

After [materialization](MATERIALIZE.md), use the exact source above with
the following command from this directory. Choose an isolated audit root
because the builder writes the selected corpus into the development view.

```bash
python3 build_pretrain_subset.py "$DATA_ROOT" --all --allow-drift --threads 96 \
  --uniref50 "$DATA_ROOT/cache/uniref50.fasta.gz" --filter identity50 \
  --audit "$DATA_ROOT/audit.json" --workdir "$DATA_ROOT/work"
```
