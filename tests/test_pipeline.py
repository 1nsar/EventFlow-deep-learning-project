"""Correctness tests for the parts of the pipeline that are easy to get wrong.

The important ones are the leakage tests: `test_features_are_causal` and
`test_splits_are_disjoint`. A feature that peeks at a later row, or a sequence
that appears in both halves of a split, would quietly inflate every validation
number in the report.

Run with:  PYTHONPATH=. pytest tests -q
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eventflow import config as C
from eventflow import data as D
from eventflow.evaluate import apply_temperature, fit_temperature, log_loss
from eventflow.features import FeatureSpec, build_features
from eventflow.models import NGramModel


def make_synthetic(n_seq: int = 40, min_len: int = 95, max_len: int = 130, seed: int = 0):
    """A small synthetic table with the same schema as the real data."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_seq):
        n = int(rng.integers(min_len, max_len))
        t = 0.0
        for i in range(n):
            t += float(rng.uniform(0.05, 3.0))
            rows.append(
                {
                    C.SEQ_ID: f"S{s:04d}",
                    C.EVENT_INDEX: i,
                    C.TIMESTAMP: t,
                    C.TARGET: C.EVENT_CLASSES[int(rng.integers(0, C.N_CLASSES))],
                    C.SEVERITY: int(rng.integers(0, C.N_SEVERITY)),
                    **{c: float(rng.normal()) for c in C.ALL_SENSORS},
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def synth():
    return D.build(make_synthetic())


# ------------------------------------------------------------------ data --
def test_targets_are_the_next_event(synth):
    rows = np.flatnonzero(synth.has_target())
    assert (synth.target[rows] == synth.events[rows + 1]).all()
    assert (synth.seq_index[rows] == synth.seq_index[rows + 1]).all()


def test_last_row_of_each_sequence_has_no_target(synth):
    assert (synth.target[synth.ends - 1] == -1).all()
    assert synth.has_target().sum() == synth.n_rows - synth.n_seq


def test_eval_mask_respects_the_test_prefix_regime(synth):
    sel = np.ones(synth.n_seq, bool)
    rows = np.flatnonzero(synth.eval_mask(sel, min_pos=90))
    # every scored row predicts an event at index >= 90
    assert (synth.pos[rows] + 1 >= 90).all()
    assert (synth.target[rows] >= 0).all()


def test_splits_are_disjoint_and_cover_everything(synth):
    fit, inner, val = D.holdout_split(synth.n_seq)
    assert not (fit & inner).any()
    assert not (fit & val).any()
    assert not (inner & val).any()
    assert (fit | inner | val).all()


def test_folds_partition_the_sequences():
    fold = D.make_folds(1000, n_folds=5, seed=1)
    assert set(np.unique(fold)) == {0, 1, 2, 3, 4}
    counts = np.bincount(fold)
    assert counts.max() - counts.min() <= 1


def test_no_sequence_spans_two_folds(synth):
    fold = D.make_folds(synth.n_seq, n_folds=5)
    for k in range(5):
        fit, inner, val = D.fold_split(fold, k)
        val_rows = set(np.flatnonzero(val[synth.seq_index]))
        fit_rows = set(np.flatnonzero(fit[synth.seq_index]))
        assert not (val_rows & fit_rows)


# -------------------------------------------------------------- features --
def test_features_are_causal(synth):
    """Changing a row must not change the features of any earlier row.

    This is the test that protects every number in the report: if a feature
    looked ahead, the validation score would be optimistic in a way that no
    amount of careful splitting could fix.
    """
    spec = FeatureSpec(use_sensors=True, use_sensor_dynamics=True, use_pair=True,
                       use_prefix_summary=True, use_recurrence=True,
                       use_local_successors=True, use_clock=True)
    base, _ = build_features(synth, spec)

    rng = np.random.default_rng(7)
    frame = synth.frame.copy()

    # corrupt the second half of EVERY sequence, including the timestamps
    keep_rows = []
    for s, e in zip(synth.starts, synth.ends):
        cut = (s + e) // 2
        keep_rows.append(np.arange(s, cut))
        frame.loc[cut:e - 1, C.TARGET] = [
            C.EVENT_CLASSES[int(i)] for i in rng.integers(0, C.N_CLASSES, e - cut)
        ]
        frame.loc[cut:e - 1, C.SEVERITY] = rng.integers(0, C.N_SEVERITY, e - cut)
        # timestamps must stay increasing, but their spacing is randomised
        base_t = frame.loc[cut - 1, C.TIMESTAMP]
        frame.loc[cut:e - 1, C.TIMESTAMP] = base_t + np.cumsum(rng.uniform(0.05, 3.0, e - cut))
        for c in C.ALL_SENSORS:
            frame.loc[cut:e - 1, c] = rng.normal(size=e - cut)

    changed, _ = build_features(D.build(frame), spec)
    keep = np.concatenate(keep_rows)

    a = base.iloc[keep].to_numpy(np.float64)
    b = changed.iloc[keep].to_numpy(np.float64)
    bad = ~np.isclose(a, b, equal_nan=True)
    if bad.any():
        cols = base.columns[bad.any(0)].tolist()
        raise AssertionError(f"these features look ahead in time: {cols}")


def test_no_sequence_sees_an_earlier_sequence(synth):
    """Randomising the first sequences entirely must leave later ones untouched.

    The boundary check below only inspects the first row of each sequence; a
    leak that first shows up at position 1 or 2 would slip past it. This test
    compares *every* row of the later sequences instead.
    """
    rng = np.random.default_rng(11)
    spec = FeatureSpec(use_sensors=True, use_sensor_dynamics=True)
    base, _ = build_features(synth, spec)

    frame = synth.frame.copy()
    corrupt_end = synth.ends[2]          # scramble sequences 0, 1 and 2
    n = corrupt_end
    frame.loc[: n - 1, C.TARGET] = [
        C.EVENT_CLASSES[int(i)] for i in rng.integers(0, C.N_CLASSES, n)
    ]
    frame.loc[: n - 1, C.SEVERITY] = rng.integers(0, C.N_SEVERITY, n)
    for c in C.ALL_SENSORS:
        frame.loc[: n - 1, c] = rng.normal(size=n)

    changed, _ = build_features(D.build(frame), spec)
    later = np.arange(synth.starts[3], synth.ends[5])
    a = base.iloc[later].to_numpy(np.float64)
    b = changed.iloc[later].to_numpy(np.float64)
    bad = ~np.isclose(a, b, equal_nan=True)
    if bad.any():
        cols = base.columns[bad.any(0)].tolist()
        raise AssertionError(f"these features cross a sequence boundary: {cols}")


def test_features_do_not_cross_sequence_boundaries(synth):
    """The first row of a sequence must not see the previous sequence."""
    feats, _ = build_features(synth, FeatureSpec())
    first = feats.iloc[synth.starts]
    # every lagged event is the "before the start" category
    for k in range(2, 9):
        assert (first[f"e{k}"] == C.N_CLASSES).all()
    # nothing has been seen yet except the event happening now, which is 0
    # events ago; every other class must be marked unseen with -1
    for k, name in enumerate(C.EVENT_CLASSES):
        is_current = synth.events[synth.starts] == k
        col = first[f"nsince_{name}"].to_numpy()
        assert (col[is_current] == 0).all()
        assert (col[~is_current] == -1).all()
    assert (first["run_length"] == 1).all()
    assert first["gap1"].isna().all()


def test_decayed_counts_reset_per_sequence(synth):
    feats, _ = build_features(synth, FeatureSpec())
    cols = [f"decay10_{c}" for c in C.EVENT_CLASSES]
    first = feats.iloc[synth.starts][cols].to_numpy()
    # at the first row only the current event has any mass
    assert np.allclose(first.sum(1), 1.0)
    assert (first.max(1) == 1.0).all()


def test_feature_spec_switches_turn_groups_off(synth):
    full, _ = build_features(synth, FeatureSpec())
    lean, _ = build_features(synth, FeatureSpec(use_gaps=False, use_severity=False))
    assert "gap1" in full.columns and "gap1" not in lean.columns
    assert "sev1" in full.columns and "sev1" not in lean.columns


# ---------------------------------------------------------------- models --
def test_ngram_outputs_a_distribution(synth):
    fit, inner, val = D.holdout_split(synth.n_seq, val_frac=0.3, inner_frac=0.1)
    model = NGramModel(3, 10.0).fit(synth, synth.train_mask(fit))
    rows = np.flatnonzero(synth.eval_mask(val))
    p = model.predict_proba(synth, rows)
    assert p.shape == (len(rows), C.N_CLASSES)
    assert np.allclose(p.sum(1), 1.0)
    assert (p > 0).all()


def test_ngram_history_interface_matches_batch_interface(synth):
    """`predict_from_history`, used by the generator, must agree with the
    batched path, or generated sequences would come from a different model."""
    fit, _, _ = D.holdout_split(synth.n_seq)
    model = NGramModel(3, 10.0).fit(synth, synth.train_mask(fit))
    rows = np.array([synth.starts[0] + 50, synth.starts[1] + 60])
    batch = model.predict_proba(synth, rows)
    for i, r in enumerate(rows):
        s = synth.starts[synth.seq_index[r]]
        hist = synth.events[s : r + 1]
        assert np.allclose(model.predict_from_history(hist), batch[i], atol=1e-10)


def test_log_loss_matches_sklearn(synth):
    from sklearn.metrics import log_loss as sk_log_loss

    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(C.N_CLASSES), size=500)
    y = rng.integers(0, C.N_CLASSES, 500)
    assert abs(log_loss(p, y) - sk_log_loss(y, p, labels=np.arange(C.N_CLASSES))) < 1e-9


def test_temperature_scaling_does_not_hurt_on_its_own_data():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(2000, C.N_CLASSES)) * 3.0
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(C.N_CLASSES, p=row) for row in p])
    # deliberately overconfident probabilities
    sharp = apply_temperature(p, 0.5)
    t = fit_temperature(sharp, y)
    assert log_loss(apply_temperature(sharp, t), y) <= log_loss(sharp, y) + 1e-9


# ------------------------------------------------- final-evaluation path --
def test_pseudo_test_set_is_shaped_like_the_real_one(synth):
    """The rehearsal must build a test set with the test set's shape.

    One prediction per sequence, made from the last row of a prefix at least
    `MIN_EVAL_POS` events long, and a label per sequence id -- so that a
    sequence skipped for being too short cannot shift the other labels.
    """
    from eventflow.final_test import _pseudo_test

    rng = np.random.default_rng(0)
    seqs = np.arange(synth.n_seq)
    test, y = _pseudo_test(synth, seqs, rng)
    assert len(y) == test.n_seq
    assert (test.lengths >= C.MIN_EVAL_POS).all()
    assert (y >= 0).all() and (y < C.N_CLASSES).all()

    # every label is the event that really follows its prefix
    for i, sid in enumerate(test.sequence_ids):
        s = int(np.flatnonzero(synth.sequence_ids == sid)[0])
        cut = int(test.lengths[i])
        assert y[i] == synth.events[synth.starts[s] + cut]


def test_holdout_split_can_keep_nothing_back_for_validation(synth):
    """The final evaluation fits on everything except the inner split."""
    fit, inner, val = D.holdout_split(synth.n_seq, val_frac=0.0, inner_frac=0.10)
    assert not val.any()
    assert not (fit & inner).any()
    assert (fit | inner).all()


def test_inner_split_halves_are_disjoint_and_cover_inner(synth):
    """Early stopping and calibration must not share a sequence."""
    fit, inner, val = D.holdout_split(synth.n_seq, val_frac=0.2, inner_frac=0.2)
    stop, calib = D.split_inner(inner)
    assert not (stop & calib).any()
    assert ((stop | calib) == inner).all()
    assert abs(int(stop.sum()) - int(calib.sum())) <= 1
    assert not (stop & fit).any() and not (calib & val).any()


def test_blend_weights_stay_on_the_simplex_and_find_the_better_member():
    """The fitted blend is a convex combination and never worse than uniform."""
    from eventflow.models.ensemble import LogProbEnsemble

    rng = np.random.default_rng(3)
    n = 600
    y = rng.integers(0, C.N_CLASSES, n)
    good = np.full((n, C.N_CLASSES), 0.4 / (C.N_CLASSES - 1))
    good[np.arange(n), y] = 0.6
    noise = rng.dirichlet(np.ones(C.N_CLASSES), size=n)
    ens = LogProbEnsemble(["good", "noise"]).fit([good, noise], y)
    w = ens.weights_
    assert np.all(w >= 0) and w.sum() == pytest.approx(1.0)
    assert w[0] > 0.8, "the informative member must carry the blend"
    blended = ens.predict_proba([good, noise])
    assert np.allclose(blended.sum(1), 1.0)
    uniform = LogProbEnsemble(["good", "noise"]).predict_proba([good, noise])
    assert log_loss(blended, y) <= log_loss(uniform, y) + 1e-9


def test_bootstrap_interval_brackets_the_score_and_resamples_whole_groups():
    from eventflow.evaluate import bootstrap_ci

    rng = np.random.default_rng(5)
    n_groups, per_group = 40, 25
    groups = np.repeat(np.arange(n_groups), per_group)
    y = rng.integers(0, C.N_CLASSES, n_groups * per_group)
    probs = rng.dirichlet(np.ones(C.N_CLASSES), size=len(y))
    lo, hi = bootstrap_ci(probs, y, groups, n_boot=300, seed=0)
    assert lo < log_loss(probs, y) < hi
    assert (lo, hi) == bootstrap_ci(probs, y, groups, n_boot=300, seed=0)
    # One group resampled with replacement is always the same rows, so the
    # interval collapses: evidence that rows are never resampled on their own.
    one = np.zeros(len(y), int)
    lo1, hi1 = bootstrap_ci(probs, y, one, n_boot=50, seed=0)
    assert lo1 == pytest.approx(hi1) == pytest.approx(log_loss(probs, y))


def test_seed_pooling_beats_neither_member(synth):
    """A pooled distribution sits between its members, never outside them."""
    from eventflow.models.ensemble import pool_log_probs

    rng = np.random.default_rng(1)
    y = rng.integers(0, C.N_CLASSES, 400)
    a = rng.dirichlet(np.ones(C.N_CLASSES), size=400)
    b = rng.dirichlet(np.ones(C.N_CLASSES), size=400)
    pooled = pool_log_probs([a, b])
    assert np.allclose(pooled.sum(1), 1.0)
    la, lb, lp = log_loss(a, y), log_loss(b, y), log_loss(pooled, y)
    assert lp <= max(la, lb) + 1e-9, "a geometric mean cannot be worse than both members"


def test_stacked_ngram_features_are_out_of_fold(synth):
    """A training row's stacked count features must not have seen its own sequence.

    One sequence has its second half rewritten. With out-of-fold stacking the
    count table used for that sequence's rows never contained it, so the
    features of its untouched first half cannot move. If the table had been
    fitted on all training rows and read back, they would -- and the trees
    would be trained on a feature that already knows part of the answer.
    """
    from eventflow.models.gbm import StackedGBMModel

    everything = np.ones(synth.n_seq, bool)
    a = StackedGBMModel(ngram_order=3, ngram_alpha=1.0)
    a._build_stack(synth, synth.train_mask(everything))

    s, e = int(synth.starts[5]), int(synth.ends[5])
    cut = (s + e) // 2
    frame = synth.frame.copy()
    rng = np.random.default_rng(3)
    frame.loc[cut:e - 1, C.TARGET] = [
        C.EVENT_CLASSES[int(i)] for i in rng.integers(0, C.N_CLASSES, e - cut)
    ]
    changed = D.build(frame)
    b = StackedGBMModel(ngram_order=3, ngram_alpha=1.0)
    b._build_stack(changed, changed.train_mask(everything))

    assert np.allclose(a._stack[s:cut - 1], b._stack[s:cut - 1])
    assert np.allclose(np.exp(a._stack).sum(1), 1.0, atol=1e-6)


# ------------------------------------------------------- deep sequence nets --
def _net_inputs(n: int = 3, T: int = 60, seed: int = 0):
    import torch

    g = torch.Generator().manual_seed(seed)
    return (
        torch.randint(0, C.N_CLASSES, (n, T), generator=g),
        torch.randint(0, C.N_GAP_BUCKETS, (n, T), generator=g),
        torch.randn(n, T, generator=g),
        torch.randint(0, C.N_SEVERITY, (n, T), generator=g),
    )


@pytest.mark.parametrize("kwargs", [
    dict(kind="gru", d_model=32, n_layers=2),
    dict(kind="lstm", d_model=32, n_layers=2),
    dict(kind="transformer", d_model=32, n_layers=2),
    dict(kind="transformer", d_model=32, n_layers=2, attention_impl="own"),
    dict(kind="transformer", d_model=32, n_layers=2, pos_encoding="rotary"),
    dict(kind="transformer", d_model=32, n_layers=2, pos_encoding="rotary", max_context=7),
    dict(kind="tcn", d_model=32, n_layers=3),
])
def test_sequence_networks_do_not_look_ahead(kwargs):
    """Rewriting every step from `cut` onwards must leave earlier outputs alone."""
    import torch

    from eventflow.models.neural import EventSequenceNet, NeuralConfig

    torch.manual_seed(0)
    net = EventSequenceNet(NeuralConfig(**kwargs)).eval()
    a, b, cut = _net_inputs(seed=0), _net_inputs(seed=1), 37
    mixed = [torch.cat([x[:, :cut], y[:, cut:]], 1) for x, y in zip(a, b)]
    with torch.no_grad():
        before, after = net(*a)[0], net(*mixed)[0]
    assert torch.allclose(before[:, :cut], after[:, :cut], atol=1e-5)
    assert not torch.allclose(before[:, cut:], after[:, cut:], atol=1e-5)


def test_convolutional_reach_is_what_the_code_says():
    """Reach of the convolutional stack: 1 + 2 (k - 1) (2^blocks - 1) steps."""
    import torch

    from eventflow.models.neural import EventSequenceNet, NeuralConfig

    torch.manual_seed(0)
    net = EventSequenceNet(NeuralConfig(kind="tcn", d_model=16, n_layers=2,
                                        kernel_size=3)).eval()
    reach, T = 1 + 2 * 2 * 3, 40
    a = _net_inputs(n=1, T=T)
    with torch.no_grad():
        base = net(*a)[0][0, -1]
        for back, visible in [(reach - 1, True), (reach, False)]:
            ev = a[0].clone()
            ev[0, T - 1 - back] = (ev[0, T - 1 - back] + 1) % C.N_CLASSES
            moved = not torch.allclose(base, net(ev, *a[1:])[0][0, -1], atol=1e-6)
            assert moved == visible


def test_own_attention_block_reproduces_the_library_layer():
    """The hand-written block is the control for rotary positions, so with the
    same weights it has to compute what `nn.TransformerEncoderLayer` computes."""
    import torch
    import torch.nn as nn

    from eventflow.models.neural import AttentionBlock

    torch.manual_seed(0)
    d, heads, T = 32, 4, 25
    ref = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.0, batch_first=True,
                                     norm_first=True, activation="gelu").eval()
    own = AttentionBlock(d, heads, 4, 0.0).eval()
    with torch.no_grad():
        own.qkv.weight.copy_(ref.self_attn.in_proj_weight)
        own.qkv.bias.copy_(ref.self_attn.in_proj_bias)
        own.proj.load_state_dict(ref.self_attn.out_proj.state_dict())
        own.ff[0].load_state_dict(ref.linear1.state_dict())
        own.ff[3].load_state_dict(ref.linear2.state_dict())
        own.norm1.load_state_dict(ref.norm1.state_dict())
        own.norm2.load_state_dict(ref.norm2.state_dict())
        x = torch.randn(2, T, d)
        blocked = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        assert torch.allclose(ref(x, src_mask=blocked), own(x, blocked), atol=1e-5)


def test_rotary_scores_depend_only_on_the_distance():
    """Shifting both positions by the same amount leaves the score unchanged."""
    import torch

    from eventflow.models.neural import rotate

    torch.manual_seed(0)
    d = 16
    freq = 1.0 / (10000 ** (torch.arange(0, d, 2).float() / d))
    q, k = torch.randn(d), torch.randn(d)

    def score(i: int, j: int) -> torch.Tensor:
        ai, aj = i * freq, j * freq
        return rotate(q, ai.cos(), ai.sin()) @ rotate(k, aj.cos(), aj.sin())

    assert torch.allclose(score(9, 4), score(109, 104), atol=1e-4)
    assert not torch.allclose(score(9, 4), score(9, 7), atol=1e-4)
