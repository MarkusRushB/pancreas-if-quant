import numpy as np
import pytest
from scripts.positive_validation import separation_metrics


def test_separated_and_reversed_groups():
    r = separation_metrics(np.array([0, 1, 2]), np.array([10, 11, 12]), 5)
    assert r['separation_auc'] == 1
    assert r['cliffs_delta'] == 1
    assert r['threshold_between_medians']
    assert r['threshold_in_p95_p05_gap']
    r = separation_metrics(np.array([10, 11, 12]), np.array([0, 1, 2]), 5)
    assert r['separation_auc'] == 0
    assert not r['threshold_between_medians']


def test_ties_have_no_separation():
    r = separation_metrics(np.ones(5), np.ones(8), 1)
    assert r['separation_auc'] == .5
    assert r['cliffs_delta'] == 0
    assert r['median_shift_in_negative_robust_sd'] is None
    assert not r['threshold_between_medians']


def test_empty_positive_is_unavailable_not_zero():
    r = separation_metrics(np.ones(5), np.array([]), None)
    assert r['separation_auc'] is None
    assert r['positive_median'] is None
    assert r['threshold_between_medians'] is None
