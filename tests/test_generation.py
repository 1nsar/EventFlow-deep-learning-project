"""Tests for the generative-analysis diagnostics.

The brief requires at least one diagnostic that is sensitive to event
*ordering*. `test_order_sensitivity` is the evidence for that claim: shuffling
each sequence leaves the unigram distribution untouched by construction, so a
diagnostic that reacts to the shuffle is genuinely measuring order.
"""
from __future__ import annotations

import numpy as np
import pytest

from eventflow.generate import (
    burst_lengths,
    duplicate_rate,
    js_divergence,
    ks_distance,
    lag_pair_js,
    matched_unique_ratio,
    nearest_neighbour_overlap,
    ngram_js,
    run_length_js,
    unique_ngram_ratio,
)

N_CLASSES = 14


@pytest.fixture(scope="module")
def corpora():
    rng = np.random.default_rng(0)
    iid = [rng.integers(0, N_CLASSES, 50) for _ in range(200)]
    shuffled = [rng.permutation(s) for s in iid]
    sticky = []
    for _ in range(200):
        s = [int(rng.integers(0, N_CLASSES))]
        for _ in range(49):
            s.append(s[-1] if rng.random() < 0.6 else int(rng.integers(0, N_CLASSES)))
        sticky.append(np.array(s))
    return iid, shuffled, sticky


def test_js_divergence_bounds():
    assert js_divergence(np.array([0.5, 0.5]), np.array([0.5, 0.5])) == pytest.approx(0.0, abs=1e-9)
    # two distributions on disjoint support differ by exactly one bit
    assert js_divergence(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(1.0, abs=1e-6)


def test_identical_corpora_score_zero(corpora):
    iid, _, _ = corpora
    copy = [s.copy() for s in iid]
    for n in (1, 2, 3):
        assert ngram_js(iid, copy, n) == pytest.approx(0.0, abs=1e-9)
    assert run_length_js(iid, copy) == pytest.approx(0.0, abs=1e-9)


def test_order_sensitivity(corpora):
    """Shuffling within sequences must leave unigram JS at zero and move the
    higher-order statistics."""
    iid, shuffled, _ = corpora
    assert ngram_js(iid, shuffled, 1) == pytest.approx(0.0, abs=1e-9)
    assert ngram_js(iid, shuffled, 3) > ngram_js(iid, shuffled, 1)


def test_run_length_separates_sticky_from_iid(corpora):
    """A generator with the right event frequencies but the wrong stickiness
    must be caught. This is the failure mode the brief warns about."""
    iid, _, sticky = corpora
    assert ngram_js(iid, sticky, 1) < 0.01          # marginals nearly match
    assert ngram_js(iid, sticky, 2) > 0.2           # ordering does not
    assert run_length_js(iid, sticky) > 0.2


def test_collapse_is_detected(corpora):
    """Greedy decoding on a sticky chain degenerates to one repeated event;
    the diversity diagnostics must make that obvious."""
    iid, _, _ = corpora
    collapsed = [np.zeros(50, int) for _ in range(200)]
    assert duplicate_rate(collapsed) > 0.99
    assert duplicate_rate(iid) < 0.05
    assert unique_ngram_ratio(collapsed, 4) < 0.01
    assert unique_ngram_ratio(iid, 4) > 0.5


def test_memorisation_check(corpora):
    iid, shuffled, _ = corpora
    reference = iid[:100]
    assert nearest_neighbour_overlap(reference, reference) > 0.99   # exact copies
    assert nearest_neighbour_overlap(shuffled, reference) < 0.2     # novel material


def test_ks_distance():
    rng = np.random.default_rng(1)
    assert ks_distance(rng.normal(size=5000), rng.normal(size=5000)) < 0.06
    assert ks_distance(rng.normal(size=5000), rng.normal(size=5000) + 3) > 0.8


def test_burst_lengths():
    assert list(burst_lengths([np.array([1, 1, 1, 2, 2, 3])])) == [3.0, 2.0, 1.0]
    assert list(burst_lengths([np.array([5])])) == [1.0]


def test_lag_pairs_see_structure_ten_steps_apart():
    """Identical corpora score zero; a period-10 pattern is told from noise."""
    rng = np.random.default_rng(2)
    iid = [rng.integers(0, N_CLASSES, 50) for _ in range(200)]
    assert lag_pair_js(iid, [s.copy() for s in iid], 10) == pytest.approx(0.0, abs=1e-9)
    # Every event equals the one ten steps earlier: same event frequencies as
    # the iid corpus, completely different relation at lag 10.
    periodic = [np.tile(rng.integers(0, N_CLASSES, 10), 5) for _ in range(200)]
    assert ngram_js(iid, periodic, 1) < 0.02
    assert lag_pair_js(iid, periodic, 10) > 0.5


def test_unique_ratio_is_compared_at_the_size_of_the_real_corpus():
    """Pooling twenty samples per prefix must not make a generator look less
    diverse than data drawn from the very same process."""
    rng = np.random.default_rng(4)
    real = [rng.integers(0, 4, 50) for _ in range(100)]
    rollouts = rng.integers(0, 4, (100, 20, 50))
    target = unique_ngram_ratio(real, 4)
    pooled = unique_ngram_ratio([row for block in rollouts for row in block], 4)
    matched = matched_unique_ratio(rollouts, 4)
    assert matched == pytest.approx(target, abs=0.01)
    assert pooled < 0.2 * target
