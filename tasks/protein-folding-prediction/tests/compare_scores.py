"""Compare two trusted paired_scores.json files from the same split."""
import argparse
import json
from pathlib import Path

import numpy as np

from grade import TRACKS, aggregate_modalities


def compare(candidate, reference, draws=2000, seed=101):
    for field in ("suite_manifest_sha256", "grader_sha256"):
        if not candidate[field] or candidate[field] != reference[field]:
            raise ValueError(f"Different or missing {field}")
    tracks = tuple(candidate["tracks"])
    if set(tracks) != set(reference["tracks"]) or set(tracks) not in (
            set(TRACKS), {"monomer_rna", "monomer_dna"}):
        raise ValueError("Expected nine tracks or the standalone nucleic acid suite")
    groups = candidate.get("near_duplicate_groups")
    if groups != reference.get("near_duplicate_groups"):
        raise ValueError("Different near-duplicate groups")
    ids = sorted({row[0] for rows in candidate["tracks"].values() for row in rows})
    if groups is None:
        groups = {rid: rid for rid in ids}
        unit = "assembly"
    else:
        if not set(ids) <= groups.keys():
            raise ValueError("Missing near-duplicate groups")
        unit = "near_duplicate_group"
    labels = sorted({groups[rid] for rid in ids})
    index = {name: i for i, name in enumerate(labels)}
    sums = np.zeros((len(labels), len(tracks)))
    counts = np.zeros_like(sums)
    differences = {}
    for j, track in enumerate(tracks):
        left, right = (run["tracks"][track] for run in (candidate, reference))
        if not left or [r[:-1] for r in left] != [r[:-1] for r in right]:
            raise ValueError(f"Unmatched targets for {track}")
        differences[track] = [a[-1] - b[-1] for a, b in zip(left, right)]
        for row, delta in zip(left, differences[track]):
            i = index[groups[row[0]]]
            sums[i, j] += delta
            counts[i, j] += 1

    deltas = dict(zip(tracks, sums.sum(axis=0) / counts.sum(axis=0)))
    overall, _ = aggregate_modalities(deltas)
    leave_one_out = {}
    for track in ("monomer_rna", "monomer_dna"):
        values = differences[track]
        if len(values) < 2:
            leave_one_out[track] = None
            continue
        total = sum(values)
        scores = [aggregate_modalities({**deltas, track: (total - x) / (len(values) - 1)})[0]
                  for x in values]
        leave_one_out[track] = {"min": min(scores), "max": max(scores),
                                "rank_reversals": sum(bool(x * overall < 0) for x in scores)}

    # Draw whole groups once per replicate, preserving dependence across tracks.
    present = counts > 0
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=present)
    group_deltas = dict(zip(tracks, means.sum(axis=0) / present.sum(axis=0)))
    group_samples = []
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(draws):
        selected = rng.integers(len(labels), size=len(labels))
        n = counts[selected].sum(axis=0)
        if np.all(n):
            sample = sums[selected].sum(axis=0) / n
            samples.append(aggregate_modalities(dict(zip(tracks, sample)))[0])
            equal = means[selected].sum(axis=0) / present[selected].sum(axis=0)
            group_samples.append(aggregate_modalities(dict(zip(tracks, equal)))[0])
    return {
        "bootstrap_unit": unit,
        "units_by_track": dict(zip(tracks, present.sum(axis=0).tolist())),
        "experimental_group_equal": {
            "track_deltas": group_deltas,
            "score_delta": aggregate_modalities(group_deltas)[0],
            "score_delta_95pct": (np.percentile(group_samples, [2.5, 97.5]).tolist()
                                  if group_samples else None),
        } if unit == "near_duplicate_group" else None,
        "score_delta": overall,
        "track_deltas": deltas,
        "tracks_improved": sum(bool(x > 0) for x in deltas.values()),
        "leave_one_target_out": leave_one_out,
        "bootstrap_draws": draws,
        "complete_draws": len(samples),
        "score_delta_95pct": np.percentile(samples, [2.5, 97.5]).tolist() if samples else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.candidate.read_text()),
                             json.loads(args.reference.read_text())), indent=2))
