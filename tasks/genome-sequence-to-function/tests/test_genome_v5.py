"""Regression tests for the two changed reward components."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "environment" / "evaluation"))
from scoring import SitePrecision
from variant_scoring import distance_report


def test_pooled_ap_groups_ties_across_windows():
    rng = np.random.default_rng(5)
    scores = rng.integers(-3, 4, size=(200, 4)).astype(np.float32)
    labels = rng.integers(0, 2, size=scores.shape)
    sites = SitePrecision()
    for start in range(0, 200, 10):
        sites.update(scores[start:start+10], labels[start:start+10])
    result = sites.report()
    expected = average_precision_score(labels, scores, average=None)
    assert result["macro_ap"] == pytest.approx(expected.mean())
    prevalence = labels.mean(axis=0)
    assert result["normalized_ap"] == pytest.approx(((expected-prevalence)/(1-prevalence)).mean())
    assert [ch["ap"] for ch in result["channels"].values()] == pytest.approx(expected)


def test_uninformative_sites():
    sites = SitePrecision()
    sites.update(np.zeros((2, 4)), np.array([[1, 0, 1, 0], [1, 0, 0, 1]]))
    result = sites.report()
    assert result["normalized_ap"] == 0
    assert result["macro_ap"] is None
    assert result["channels"]["donor+"]["ap"] == 1
    assert result["channels"]["acceptor+"]["ap"] is None


def test_enhancer_strata_use_coordinates_and_correct_prevalence():
    distances = np.array([9, 10, 11, 10_000, 12_000, 50_000])
    queries = pd.DataFrame(dict(perturbation_id=range(6), edit_start=distances-1,
                                edit_end=distances+1, input_start=-524_288))
    frame = pd.DataFrame(dict(perturbation_id=range(6), target=[1, 1, 0, 0, 1, 0],
                              prediction=[1, 1, 1, 0, 0, -1]))
    report = distance_report(frame, queries.iloc[::-1])
    assert report["matched_concordance"] == pytest.approx(0)
    assert report["scored_positives"] == 3
    assert report["distance_strata"][1]["negatives"] == 1
    assert report["distance_strata"][2]["negatives"] == 1
    frame["prediction"] = -distances
    assert distance_report(frame, queries)["matched_concordance"] == 0
    frame["prediction"] = frame.target
    assert distance_report(frame, queries)["matched_concordance"] == 1
    with pytest.raises(ValueError, match="Missing enhancer coordinates"):
        distance_report(frame, queries.iloc[1:])
