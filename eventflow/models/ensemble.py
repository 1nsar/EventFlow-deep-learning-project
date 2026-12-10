"""Weighted log-probability ensemble.

Combining in log space is a geometric mean of the member distributions, which
is the right thing for log loss: it is conservative, so a member that is
confidently wrong is pulled back by the others rather than averaged in.

The weights are fitted on the inner split by projected gradient descent on the
simplex, never on the validation fold that the reported number comes from.
"""
from __future__ import annotations

import numpy as np

from ..evaluate import log_loss


def _project_to_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto {w : w >= 0, sum w = 1}."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho = np.flatnonzero(u * np.arange(1, len(v) + 1) > (css - 1))[-1]
    theta = (css[rho] - 1) / (rho + 1)
    return np.maximum(v - theta, 0)


def pool_log_probs(member_probs: list[np.ndarray]) -> np.ndarray:
    """Uniform geometric mean of several probability matrices.

    Used to pool several training seeds of one architecture into a single
    ensemble member. The weights are deliberately not fitted: seeds of one
    architecture are exchangeable, so there is nothing to learn beyond noise,
    and a fitted weight per seed is one more thing the calibration split has to
    pay for.
    """
    z = np.mean([np.log(np.clip(p, 1e-15, None)) for p in member_probs], axis=0)
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


class LogProbEnsemble:
    """Fit non-negative weights summing to one over member probability matrices."""

    def __init__(self, names: list[str]):
        self.names = names
        self.weights_ = np.ones(len(names)) / len(names)

    def fit(self, member_probs: list[np.ndarray], y: np.ndarray, *, steps: int = 400, lr: float = 0.5):
        """Fit simplex weights by projected gradient descent.

        Three safeguards, because a fixed step size on this objective can
        oscillate between simplex vertices once the members are sharp: the step
        decays, the best iterate seen is kept rather than the last one, and the
        result is compared against uniform weights so the fit can never be worse
        than the obvious default.
        """
        logs = np.stack([np.log(np.clip(p, 1e-15, None)) for p in member_probs])  # (M, n, K)
        rows = np.arange(len(y))

        def blend_loss(w: np.ndarray) -> float:
            z = np.tensordot(w, logs, axes=(0, 0))
            z -= z.max(1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(1, keepdims=True)
            return log_loss(p, y)

        uniform = np.ones(len(member_probs)) / len(member_probs)
        w = uniform.copy()
        best_w, best_loss = w.copy(), blend_loss(w)

        for step in range(steps):
            z = np.tensordot(w, logs, axes=(0, 0))
            z -= z.max(1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(1, keepdims=True)
            # d/dw_m of mean CE = mean over rows of ( <p, log_m> - log_m[true] )
            grad = np.array([
                float((p * logs[m]).sum(1).mean() - logs[m][rows, y].mean())
                for m in range(len(w))
            ])
            w = _project_to_simplex(w - (lr / (1 + 0.01 * step)) * grad)
            loss = blend_loss(w)
            if loss < best_loss:
                best_loss, best_w = loss, w.copy()

        self.weights_ = best_w if best_loss <= blend_loss(uniform) else uniform
        self.fitted_loss_ = best_loss
        return self

    def predict_proba(self, member_probs: list[np.ndarray]) -> np.ndarray:
        logs = np.stack([np.log(np.clip(p, 1e-15, None)) for p in member_probs])
        z = np.tensordot(self.weights_, logs, axes=(0, 0))
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(1, keepdims=True)

    def report(self) -> dict[str, float]:
        return {n: round(float(w), 4) for n, w in zip(self.names, self.weights_)}


def greedy_selection(
    member_probs: dict[str, np.ndarray], y: np.ndarray, *, max_members: int = 5
) -> list[str]:
    """Caruana-style greedy ensemble selection with replacement.

    A cheap, well-behaved alternative to fitting weights directly; useful as a
    cross-check that the fitted weights are not an artefact of the optimiser.
    """
    names = list(member_probs)
    chosen: list[str] = []
    current = None
    best_overall = float("inf")
    for _ in range(max_members):
        best, best_name = float("inf"), None
        for n in names:
            trial = (
                np.log(np.clip(member_probs[n], 1e-15, None))
                if current is None
                else (current * len(chosen) + np.log(np.clip(member_probs[n], 1e-15, None)))
                / (len(chosen) + 1)
            )
            z = trial - trial.max(1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(1, keepdims=True)
            score = log_loss(p, y)
            if score < best:
                best, best_name = score, n
        if best > best_overall - 1e-5 and chosen:
            break
        best_overall = best
        chosen.append(best_name)
        add = np.log(np.clip(member_probs[best_name], 1e-15, None))
        current = add if current is None else (current * (len(chosen) - 1) + add) / len(chosen)
    return chosen
