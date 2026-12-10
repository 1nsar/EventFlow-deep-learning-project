"""Regression tests for the two silent-corruption bugs in the sequence models.

Both were latent: the code happened to be called in a way that avoided them.
Both would have produced plausible, wrong numbers rather than an error, which is
exactly the kind of bug that survives to a submission. These tests fail if
either is reintroduced.
"""
from __future__ import annotations

import numpy as np
import pytest

from eventflow import config as C
from eventflow import data as D
from eventflow.models.neural import PAD_GAP, PAD_SEV, NeuralConfig, NeuralModel

from .test_pipeline import make_synthetic


@pytest.fixture(scope="module")
def tiny_model():
    """A briefly-trained small model; quality is irrelevant, behaviour is not."""
    dataset = D.build(make_synthetic(n_seq=30, min_len=95, max_len=120, seed=3))
    fit, inner, _ = D.holdout_split(dataset.n_seq, val_frac=0.2, inner_frac=0.2)
    cfg = NeuralConfig(kind="gru", d_model=32, n_layers=1, emb_dim=16,
                       use_severity=False, predict_gap=True, max_epochs=1)
    model = NeuralModel(cfg).fit(dataset, fit, inner, verbose=False)
    return model, dataset


def test_prediction_cache_is_keyed_on_the_dataset_not_its_size(tiny_model):
    """Two different datasets with the same number of sequences must not share
    cached tensors.

    Keying the cache on `n_seq` alone meant the second dataset silently reused
    the first one's padded events, returning probabilities computed from the
    wrong history at the right slots.
    """
    model, _ = tiny_model
    a = D.build(make_synthetic(n_seq=8, min_len=95, max_len=100, seed=11))
    b = D.build(make_synthetic(n_seq=8, min_len=95, max_len=100, seed=22))
    assert a.n_seq == b.n_seq

    rows = np.array([a.starts[0] + 50, a.starts[1] + 60])

    # predict on `a`, then on `b`, then on `a` again
    pa_first = model.predict_proba(a, rows)
    pb = model.predict_proba(b, rows)
    pa_again = model.predict_proba(a, rows)

    # `a` must give the same answer both times -- order independence
    assert np.allclose(pa_first, pa_again, atol=1e-6)
    # and `b` must give a genuinely different answer, not `a`'s cached one
    assert not np.allclose(pa_first, pb, atol=1e-4)

    # the fresh-model answer for `b` is the ground truth
    fresh = NeuralModel(model.cfg)
    fresh.net = model.net
    fresh.gap_edges_ = model.gap_edges_
    fresh.log_gap_stats_ = model.log_gap_stats_
    assert np.allclose(pb, fresh.predict_proba(b, rows), atol=1e-6)


def _prefix(dataset, seq: int, length: int) -> dict:
    start = dataset.starts[seq]
    sl = slice(start, start + length)
    return {
        "events": dataset.events[sl],
        "gap_bucket": np.full(length, PAD_GAP, np.int64),
        "log_gap": np.zeros(length, np.float32),
        "severity": np.full(length, PAD_SEV, np.int64),
    }


def test_generation_is_unaffected_by_other_prefixes_in_the_batch(tiny_model):
    """A prefix must generate the same continuation alone as in a mixed batch.

    Prefixes used to be left-padded into one batch while the model was trained
    right-padded, so a short prefix batched with a long one was shifted in
    position and, for the recurrent models, had its hidden state run through
    padding first. Grouping by length removes the padding entirely.
    """
    model, dataset = tiny_model
    short = _prefix(dataset, 0, 40)
    long = _prefix(dataset, 1, 90)

    alone = model.generate([short], n_steps=8, n_samples=2, greedy=True, seed=5)
    mixed = model.generate([short, long], n_steps=8, n_samples=2, greedy=True, seed=5)

    assert np.array_equal(alone["events"][0], mixed["events"][0]), (
        "a prefix's continuation changed because of an unrelated prefix in the batch"
    )


def test_generation_shapes_and_values(tiny_model):
    model, dataset = tiny_model
    prefixes = [_prefix(dataset, i, 50) for i in range(4)]
    out = model.generate(prefixes, n_steps=6, n_samples=3, seed=0)

    assert out["events"].shape == (4, 3, 6)
    assert out["events"].min() >= 0
    assert out["events"].max() < C.N_CLASSES, "an invalid class id was generated"
    assert "gap_buckets" in out and out["gap_buckets"].shape == (4, 3, 6)


def test_greedy_is_deterministic_and_sampling_is_not(tiny_model):
    model, dataset = tiny_model
    prefixes = [_prefix(dataset, i, 50) for i in range(3)]

    g1 = model.generate(prefixes, 10, 2, greedy=True, seed=0)["events"]
    g2 = model.generate(prefixes, 10, 2, greedy=True, seed=999)["events"]
    assert np.array_equal(g1, g2), "greedy decoding must not depend on the seed"

    s1 = model.generate(prefixes, 10, 2, seed=1)["events"]
    s2 = model.generate(prefixes, 10, 2, seed=2)["events"]
    assert not np.array_equal(s1, s2), "sampling must depend on the seed"


def test_probabilities_are_a_distribution(tiny_model):
    model, dataset = tiny_model
    rows = np.flatnonzero(dataset.has_target())[:200]
    p = model.predict_proba(dataset, rows)
    assert p.shape == (len(rows), C.N_CLASSES)
    assert np.allclose(p.sum(1), 1.0, atol=1e-5)
    assert (p > 0).all()
