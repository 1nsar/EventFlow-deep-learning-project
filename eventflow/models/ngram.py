"""Hierarchical smoothed n-gram over event tokens.

This is the count-based reference model. It has no learned parameters beyond
the counts themselves and one smoothing constant per order, which makes it a
clean floor to measure the other models against.

Smoothing is hierarchical Dirichlet backoff: the distribution at order k is
shrunk towards the distribution at order k-1,

    p_k(x | c) = ( count(c, x) + a_k * p_{k-1}(x | c') ) / ( count(c) + a_k )

starting from the uniform distribution. Contexts that were never observed fall
back to the next shorter context automatically, because the numerator and
denominator are then both zero and the expression reduces to the parent.
"""
from __future__ import annotations

import numpy as np

from .. import config as C
from ..data import SequenceData


class NGramModel:
    def __init__(self, max_order: int = 4, alpha: float | list[float] = 30.0):
        self.max_order = max_order
        self.alpha = alpha
        self.tables_: list[np.ndarray] = []

    # ------------------------------------------------------------------ --
    def _context(self, data: SequenceData, order: int) -> np.ndarray:
        """Pack the last `order` events into one integer id, -1 if unavailable."""
        K = C.N_CLASSES
        if order == 0:
            return np.zeros(data.n_rows, np.int64)
        ctx = np.zeros(data.n_rows, np.int64)
        rows = np.arange(data.n_rows)
        for k in range(order):
            ctx += data.events[rows - k] * (K**k)
        ctx[data.pos < order - 1] = -1
        return ctx

    def _alpha_for(self, order: int) -> float:
        if isinstance(self.alpha, (list, tuple, np.ndarray)):
            return float(self.alpha[order])
        return float(self.alpha)

    # ------------------------------------------------------------------ --
    def fit(self, data: SequenceData, train_mask: np.ndarray) -> "NGramModel":
        K = C.N_CLASSES
        y = data.target
        self.tables_ = []
        for order in range(self.max_order + 1):
            ctx = self._context(data, order)
            use = train_mask & (ctx >= 0)
            counts = np.bincount(
                ctx[use] * K + y[use], minlength=(K**order) * K
            ).reshape(K**order, K).astype(np.float64)
            self.tables_.append(counts)
        return self

    def predict_proba(self, data: SequenceData, rows: np.ndarray) -> np.ndarray:
        K = C.N_CLASSES
        probs = np.full((len(rows), K), 1.0 / K)
        for order in range(self.max_order + 1):
            ctx = self._context(data, order)[rows]
            counts = self.tables_[order]
            ok = ctx >= 0
            a = self._alpha_for(order)
            num = np.zeros((len(rows), K))
            den = np.zeros(len(rows))
            if ok.any():
                num[ok] = counts[ctx[ok]]
                den[ok] = counts[ctx[ok]].sum(1)
            updated = (num + a * probs) / (den[:, None] + a)
            probs = np.where(ok[:, None], updated, probs)
        return probs

    # Convenience for the generator: distribution given an explicit history.
    def predict_from_history(self, history: np.ndarray) -> np.ndarray:
        K = C.N_CLASSES
        probs = np.full(K, 1.0 / K)
        for order in range(self.max_order + 1):
            if order > len(history):
                break
            if order == 0:
                ctx = 0
            else:
                ctx = int(sum(history[-1 - k] * (K**k) for k in range(order)))
            counts = self.tables_[order][ctx]
            a = self._alpha_for(order)
            probs = (counts + a * probs) / (counts.sum() + a)
        return probs
