"""Gradient-boosted trees on causal history features.

This is the required shallow / classical approach. It sees the same information
as the sequence models, but only through features we designed by hand, which is
exactly what makes the comparison with the deep models informative: it measures
how much of the gain comes from learning the representation rather than from
being handed one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import config as C
from ..data import SequenceData
from ..features import FeatureSpec, build_features


class GBMModel:
    def __init__(
        self,
        spec: FeatureSpec | None = None,
        *,
        max_iter: int = 400,
        learning_rate: float = 0.08,
        max_leaf_nodes: int = 63,
        min_samples_leaf: int = 40,
        l2_regularization: float = 1.0,
        max_features: float = 1.0,
        max_train_rows: int | None = None,
        random_state: int = C.RANDOM_STATE,
    ):
        self.spec = spec or FeatureSpec()
        self.params = dict(
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            max_features=max_features,
            random_state=random_state,
        )
        self.max_train_rows = max_train_rows
        self.random_state = random_state
        self.model_: HistGradientBoostingClassifier | None = None
        self.columns_: list[str] = []

    def _frame(self, data: SequenceData) -> tuple[pd.DataFrame, list[str]]:
        # Keyed on the dataset object itself. `id(data)` would be wrong twice
        # over: `is not` on a fresh int never matches, so the cache never hit,
        # and CPython reuses addresses, so a hit could serve the wrong features.
        if getattr(self, "_cache_for", None) is not data:
            self._cache = build_features(data, self.spec)
            self._cache_for = data
        return self._cache

    def fit(
        self,
        data: SequenceData,
        train_mask: np.ndarray,
        inner_mask: np.ndarray | None = None,
    ) -> "GBMModel":
        X, categorical = self._frame(data)
        self.columns_ = list(X.columns)
        rows = np.flatnonzero(train_mask)
        if self.max_train_rows is not None and len(rows) > self.max_train_rows:
            rng = np.random.default_rng(self.random_state)
            rows = rng.choice(rows, self.max_train_rows, replace=False)

        cat_idx = [self.columns_.index(c) for c in categorical]
        params = dict(self.params)

        # Early stopping on an explicit, sequence-disjoint validation set.
        # scikit-learn's own `validation_fraction` splits *rows*, and
        # consecutive rows of one sequence differ only by a one-step shift of
        # the lag features -- so its internal validation rows are near-duplicates
        # of its internal training rows and the stopping signal is meaningless.
        # Passing X_val/y_val keeps the stopping decision at sequence level, the
        # same rule the rest of the project follows.
        val_rows = np.flatnonzero(inner_mask) if inner_mask is not None else np.array([], int)
        if len(val_rows) > 0:
            params["early_stopping"] = True
            params["n_iter_no_change"] = 25
            params.pop("validation_fraction", None)
            self.model_ = HistGradientBoostingClassifier(
                categorical_features=cat_idx or None, validation_fraction=None, **params
            )
            self.model_.fit(
                X.iloc[rows], data.target[rows],
                X_val=X.iloc[val_rows], y_val=data.target[val_rows],
            )
        else:
            params["early_stopping"] = False
            self.model_ = HistGradientBoostingClassifier(
                categorical_features=cat_idx or None, **params
            )
            self.model_.fit(X.iloc[rows], data.target[rows])
        self.n_iter_ = self.model_.n_iter_
        return self

    def predict_proba(self, data: SequenceData, rows: np.ndarray) -> np.ndarray:
        X, _ = self._frame(data)
        raw = self.model_.predict_proba(X.iloc[rows])
        # Map scikit-learn's class order onto the project-wide class order.
        out = np.zeros((len(rows), C.N_CLASSES))
        out[:, self.model_.classes_.astype(int)] = raw
        return out


class StackedGBMModel(GBMModel):
    """Boosted trees that are also handed a count model's opinion.

    Trees see the previous events as sixteen separate categorical columns, and
    recovering an exact five-event context from those takes five levels of
    depth and enough rows in every leaf. A smoothed n-gram does that lookup
    directly. Here its log-probabilities are appended as fourteen extra
    columns, so the trees start from the count model and learn the correction.

    The n-gram columns for the training rows are produced out-of-fold over
    sequences. Fitting the count table on all training rows and then reading it
    back for those same rows would hand the trees a feature that has already
    seen each row's answer -- sharp on the training rows, blunter everywhere
    else -- and they would learn to trust it more than it deserves.
    """

    def __init__(self, spec: FeatureSpec | None = None, *, ngram_order: int = 5,
                 ngram_alpha: float = 100.0, n_stack_folds: int = 4, **kw):
        super().__init__(spec, **kw)
        self.ngram_order = ngram_order
        self.ngram_alpha = ngram_alpha
        self.n_stack_folds = n_stack_folds
        self._stack: np.ndarray | None = None
        self._stack_for = None

    def _ngram(self):
        from .ngram import NGramModel
        return NGramModel(self.ngram_order, self.ngram_alpha)

    def _build_stack(self, data: SequenceData, train_mask: np.ndarray) -> None:
        all_rows = np.arange(data.n_rows)
        self.ngram_ = self._ngram().fit(data, train_mask)
        stack = self.ngram_.predict_proba(data, all_rows)

        seqs = np.unique(data.seq_index[train_mask])
        rng = np.random.default_rng(self.random_state)
        fold_of = rng.integers(0, self.n_stack_folds, size=len(seqs))
        for f in range(self.n_stack_folds):
            held = np.isin(data.seq_index, seqs[fold_of == f])
            rows = np.flatnonzero(held)
            oof = self._ngram().fit(data, train_mask & ~held)
            stack[rows] = oof.predict_proba(data, rows)
        self._stack = np.log(np.clip(stack, 1e-9, None))
        self._stack_for = data

    def _frame(self, data: SequenceData) -> tuple[pd.DataFrame, list[str]]:
        if getattr(self, "_stacked_for", None) is not data:
            X, categorical = super()._frame(data)
            if self._stack_for is data:
                stack = self._stack
            else:
                # Unseen data (the test file): no row of it was in the count
                # table, so the single full-training table is the right one.
                p = self.ngram_.predict_proba(data, np.arange(data.n_rows))
                stack = np.log(np.clip(p, 1e-9, None))
            extra = pd.DataFrame(
                stack, columns=[f"ngram_{c}" for c in C.EVENT_CLASSES], index=X.index)
            self._stacked = (pd.concat([X, extra], axis=1), categorical)
            self._stacked_for = data
        return self._stacked

    def fit(self, data: SequenceData, train_mask: np.ndarray,
            inner_mask: np.ndarray | None = None) -> "StackedGBMModel":
        self._build_stack(data, train_mask)
        self._stacked_for = None
        return super().fit(data, train_mask, inner_mask)
