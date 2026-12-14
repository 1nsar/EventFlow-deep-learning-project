"""Metrics, probability calibration and error analysis."""
from __future__ import annotations

import numpy as np

from . import config as C


def log_loss(probs: np.ndarray, y: np.ndarray) -> float:
    """Multiclass log loss. `probs` is (n, K) and rows must sum to 1."""
    if probs.shape[0] != len(y):
        raise ValueError(f"probs has {probs.shape[0]} rows but y has {len(y)}")
    p = np.clip(probs[np.arange(len(y)), y], 1e-15, None)
    return float(-np.log(p).mean())


def accuracy(probs: np.ndarray, y: np.ndarray) -> float:
    return float((probs.argmax(1) == y).mean())


def top_k_accuracy(probs: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    top = np.argpartition(-probs, k - 1, axis=1)[:, :k]
    return float((top == y[:, None]).any(1).mean())


# ----------------------------------------------------------- calibration --
def fit_temperature(probs: np.ndarray, y: np.ndarray) -> float:
    """Fit a single temperature on held-out probabilities by golden-section search.

    Dividing the logits by T > 1 softens the distribution. For a fixed set of
    logits, log loss is convex in 1/T, so it has a single minimum in log T and
    a 1-D search is enough; it is far more robust than a gradient optimiser.

    Must be fitted on data that was not used to fit the model and not used to
    report the final number -- in this project, the inner split.
    """
    logits = np.log(np.clip(probs, 1e-15, None))

    def loss(log_t: float) -> float:
        z = logits / np.exp(log_t)
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        return log_loss(p, y)

    lo, hi = -1.5, 1.5
    phi = (np.sqrt(5) - 1) / 2
    a, b = hi - phi * (hi - lo), lo + phi * (hi - lo)
    fa, fb = loss(a), loss(b)
    for _ in range(40):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - phi * (hi - lo)
            fa = loss(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + phi * (hi - lo)
            fb = loss(b)
    return float(np.exp((lo + hi) / 2))


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    z = np.log(np.clip(probs, 1e-15, None)) / temperature
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """ECE of the top-1 confidence."""
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


# -------------------------------------------------------- error analysis --
def per_class_log_loss(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Mean log loss of the examples whose true next event is each class."""
    out = {}
    for k, name in enumerate(C.EVENT_CLASSES):
        m = y == k
        out[name] = log_loss(probs[m], y[m]) if m.any() else float("nan")
    return out


def log_loss_by_group(probs: np.ndarray, y: np.ndarray, group: np.ndarray) -> dict:
    """Log loss split by an arbitrary integer grouping (prefix length bucket,
    current event type, ...)."""
    out = {}
    for g in np.unique(group):
        m = group == g
        out[int(g)] = {"n": int(m.sum()), "log_loss": log_loss(probs[m], y[m])}
    return out


def confusion(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Top-1 confusion matrix, rows = true class, columns = predicted."""
    pred = probs.argmax(1)
    m = np.zeros((C.N_CLASSES, C.N_CLASSES), np.int64)
    np.add.at(m, (y, pred), 1)
    return m


def reliability_curve(probs: np.ndarray, y: np.ndarray, n_bins: int = 15):
    """(mean confidence, empirical accuracy, count) per confidence bin."""
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    xs, ys, ns = [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.sum() >= 20:
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
            ns.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ns)


def bootstrap_ci(
    probs: np.ndarray, y: np.ndarray, groups: np.ndarray, n_boot: int = 200, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap CI for log loss, resampling whole sequences.

    Resampling at sequence level (not row level) is what makes the interval
    honest here, because rows inside a sequence are strongly dependent.
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in uniq}
    losses = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([index[g] for g in pick])
        losses.append(log_loss(probs[rows], y[rows]))
    return float(np.percentile(losses, 2.5)), float(np.percentile(losses, 97.5))
