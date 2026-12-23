# UniRef50 exact-match audit after the HIPPIE migration

The default `exact` policy removed **3,961 of 39,724,282** eligible records
(0.00997%). It retained **39,720,321** records with 10,379,098,080 residues.
An independent scan of the output FASTA found **zero exact matches** against
1,137,001 distinct held-out sequences (1,200,728 occurrences). Both chains
of each pair are included, using complete sequences before starter truncation.

The policy checks full-string equality without a heuristic search or hit cap.
It keeps nonidentical homologs, including near matches. This run measures
exact overlap only. It provides no estimate of similarity-based overlap or
the effect of filtering on model quality. The older three-policy comparison
used the former PEER Human PPI split.

## Overlap by task

Eval counts distinct held-out sequence strings. Hits count eligible UniRef50
IDs with a full-length match. Matched eval counts the distinct evaluation
sequences involved. Remaining counts matching IDs after removal. A candidate
can match multiple tasks and is removed only once.

| Task | Eval | Hits | Matched eval | Remaining |
| --- | ---: | ---: | ---: | ---: |
| `binary_localization` | 1,746 | 1,217 | 1,217 | 0 |
| `flip2` | 240,992 | 0 | 0 | 0 |
| `fold` | 718 | 25 | 25 | 0 |
| `human_ppi` | 1,780 | 1,348 | 1,348 | 0 |
| `ppi_affinity` | 343 | 1 | 1 | 0 |
| `proteingym_supervised` | 57,123 | 3 | 3 | 0 |
| `proteingym_zero_shot` | 830,545 | 3 | 3 | 0 |
| `secondary_structure` | 434 | 55 | 55 | 0 |
| `solubility` | 1,999 | 302 | 302 | 0 |
| `subcellular_localization` | 2,768 | 1,992 | 1,992 | 0 |
| `yeast_ppi` | 373 | 298 | 298 | 0 |

## Reproduction

- UniRef50 2026_04, SHA-256 `ddaae384703787f405e3ef8cad9723eb3ed2757617452cd0a71417c6b369288f`.
  The benchmark's formal release pin remains 2026_03. This analysis used
  `--allow-drift` on the same source as the earlier audit. Results apply
  to this snapshot only.
- 41,243,524 records scanned, 1,519,242 outside 30–1,024 residues. No sampling.
  The [fitness](fitness-splits.json) and [HIPPIE](hippie-splits.json) split
  fingerprints identify the revised inputs. The [audit JSON](uniref50-audit.json)
  includes the verifier manifest hash and pre/post counts.
- The default build including the exact audit took 7 min 15 s. A separate
  explicit `--filter exact` build took 8 min 12 s. Both produced identical
  manifests and FASTA SHA-256 `0eef926f1c87d48499c3195c3ff1c3866cc4e69db1107c967555cf83d183a8ba`.
  Times exclude downstream materialization and the independent output scan.

After [materialization](MATERIALIZE.md), run from this directory using the
snapshot above. The command replaces the pretraining corpus. Use a separate
data root to preserve an existing build.

```bash
python3 build_pretrain_subset.py "$DATA_ROOT" --all --allow-drift \
  --uniref50 "$DATA_ROOT/cache/uniref50.fasta.gz" \
  --release-note "$DATA_ROOT/cache/uniref50.release_note" \
  --exact-audit "$DATA_ROOT/exact-audit.json" --workdir "$DATA_ROOT/work"
```
