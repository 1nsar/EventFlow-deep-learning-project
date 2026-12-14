"""Loading, encoding and splitting of the EventFlow data.

The whole project depends on three things being right here:

1. Sequences are kept whole. A `sequence_id` is never split across folds.
2. The next-event target is built inside a sequence and the final event of a
   sequence has no target.
3. Evaluation scores only predictions of events at index >= MIN_EVAL_POS, which
   is the regime the provided test set is drawn from.

Nothing in this module learns anything from data, so it cannot leak. Everything
that *is* fitted (priors, counts, scalers, calibration) lives in the models and
is given only training-fold rows.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


@dataclass
class SequenceData:
    """Flat, sequence-aware view of an event table.

    All arrays are row-aligned and ordered by (sequence_id, event_index).

    Attributes
    ----------
    events : (n_rows,) int64        event class index, 0..N_CLASSES-1
    seq_index : (n_rows,) int64     which sequence each row belongs to
    pos : (n_rows,) int64           position within its sequence, 0-based
    starts, ends : (n_seq,) int64   row slice of each sequence
    timestamp, gap : (n_rows,) float64
    severity : (n_rows,) int64
    sensors : (n_rows, n_sensor) float64
    target : (n_rows,) int64        next event, or -1 for the last row
    """

    frame: pd.DataFrame
    events: np.ndarray
    seq_index: np.ndarray
    pos: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    timestamp: np.ndarray
    gap: np.ndarray
    severity: np.ndarray
    sensors: np.ndarray
    sensor_names: list[str]
    target: np.ndarray
    sequence_ids: np.ndarray

    @property
    def n_rows(self) -> int:
        return len(self.events)

    @property
    def n_seq(self) -> int:
        return len(self.starts)

    @property
    def lengths(self) -> np.ndarray:
        return self.ends - self.starts

    def has_target(self) -> np.ndarray:
        """Rows whose next event is observed (i.e. not the last of a sequence)."""
        return self.target >= 0

    def eval_mask(self, seq_selector: np.ndarray, min_pos: int = C.MIN_EVAL_POS) -> np.ndarray:
        """Rows used for scoring: in the selected sequences, with a target, and
        predicting an event at index >= `min_pos`.

        A row at position `p` predicts the event at index `p + 1`, so the
        condition on the predicted index is `p + 1 >= min_pos`.
        """
        row_sel = seq_selector[self.seq_index]
        return row_sel & self.has_target() & (self.pos + 1 >= min_pos)

    def train_mask(self, seq_selector: np.ndarray) -> np.ndarray:
        """Rows usable for fitting: in the selected sequences, with a target."""
        return seq_selector[self.seq_index] & self.has_target()


def _encode_events(values: pd.Series) -> np.ndarray:
    lookup = {c: i for i, c in enumerate(C.EVENT_CLASSES)}
    unknown = set(values.unique()) - set(lookup)
    if unknown:
        raise ValueError(f"unexpected event types in data: {sorted(unknown)}")
    return values.map(lookup).to_numpy(np.int64)


def build(frame: pd.DataFrame, *, with_target: bool = True) -> SequenceData:
    """Turn a raw EventFlow table into a `SequenceData`."""
    frame = frame.sort_values([C.SEQ_ID, C.EVENT_INDEX], kind="mergesort").reset_index(drop=True)

    sid = frame[C.SEQ_ID].to_numpy()
    starts = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1]])
    ends = np.r_[starts[1:], len(sid)]
    lengths = ends - starts
    seq_index = np.repeat(np.arange(len(starts)), lengths)
    pos = np.arange(len(sid)) - np.repeat(starts, lengths)

    events = _encode_events(frame[C.TARGET])

    timestamp = frame[C.TIMESTAMP].to_numpy(np.float64)
    gap = np.r_[np.nan, np.diff(timestamp)]
    gap[starts] = np.nan  # first event of a sequence has no preceding gap

    if with_target:
        is_last = np.zeros(len(sid), bool)
        is_last[ends - 1] = True
        target = np.r_[events[1:], -1].copy()
        target[is_last] = -1
    else:
        target = np.full(len(sid), -1, np.int64)

    sensor_names = [c for c in C.ALL_SENSORS if c in frame.columns]
    sensors = frame[sensor_names].to_numpy(np.float64) if sensor_names else np.zeros((len(sid), 0))

    severity = (
        frame[C.SEVERITY].to_numpy(np.int64)
        if C.SEVERITY in frame.columns
        else np.zeros(len(sid), np.int64)
    )

    return SequenceData(
        frame=frame,
        events=events,
        seq_index=seq_index,
        pos=pos,
        starts=starts,
        ends=ends,
        timestamp=timestamp,
        gap=gap,
        severity=severity,
        sensors=sensors,
        sensor_names=sensor_names,
        target=target,
        sequence_ids=sid[starts],
    )


def load_train(path: Path | None = None, *, cache: bool = True) -> SequenceData:
    """Load the training CSV (with a parquet cache, which is ~20x faster)."""
    path = Path(path) if path is not None else C.TRAIN_CSV
    cache_path = C.DATA_DIR / "cache" / (path.stem + ".parquet")
    if cache and cache_path.exists():
        frame = pd.read_parquet(cache_path)
    else:
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Place the three EventFlow CSV files in {C.DATA_DIR}/ "
                "(see the README)."
            )
        frame = pd.read_csv(path)
        if cache:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(cache_path, index=False)
    return build(frame)


def load_test() -> tuple[SequenceData, np.ndarray]:
    """Load the held-out test prefixes and their labels.

    Returns the prefix data and the true next-event class for each sequence,
    aligned to `data.sequence_ids`. This is used exactly once, at the end.
    """
    for p in (C.TEST_CSV, C.TEST_LABELS_CSV):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found; place the test files in {C.DATA_DIR}/")
    frame = pd.read_csv(C.TEST_CSV)
    labels = pd.read_csv(C.TEST_LABELS_CSV)
    data = build(frame, with_target=False)

    if not labels[C.SEQ_ID].is_unique:
        raise ValueError("test label file has duplicate sequence_id values")
    label_map = labels.set_index(C.SEQ_ID)["next_event"]
    missing = set(data.sequence_ids) - set(label_map.index)
    if missing:
        raise ValueError(f"{len(missing)} test sequences have no label")
    y = _encode_events(pd.Series(label_map.loc[data.sequence_ids].to_numpy()))
    return data, y


# ------------------------------------------------------------------ splits --
def make_folds(n_seq: int, n_folds: int = C.N_FOLDS, seed: int = C.RANDOM_STATE) -> np.ndarray:
    """Assign every sequence to one of `n_folds` folds.

    Splitting at sequence level is the whole point: a system's history must not
    appear in both the fitting and the scoring half, or local context would leak.
    """
    rng = np.random.default_rng(seed)
    fold = np.empty(n_seq, np.int64)
    order = rng.permutation(n_seq)
    for i, idx in enumerate(np.array_split(order, n_folds)):
        fold[idx] = i
    return fold


def holdout_split(
    n_seq: int,
    *,
    val_frac: float = 0.20,
    inner_frac: float = 0.08,
    seed: int = C.RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single three-way split used for fast development.

    Returns boolean masks (fit, inner, val) over sequences.

    `inner` is a slice of the training half held back for early stopping and
    probability calibration, so that nothing is fitted on `val`. The sweeps do
    compare candidates on `val`, so a selected configuration's score there is
    slightly optimistic; cross-validation and the test set measure by how much.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_seq)
    n_val = int(round(val_frac * n_seq))
    n_inner = int(round(inner_frac * n_seq))
    val = np.zeros(n_seq, bool)
    inner = np.zeros(n_seq, bool)
    val[order[:n_val]] = True
    inner[order[n_val : n_val + n_inner]] = True
    fit = ~(val | inner)
    return fit, inner, val


def split_inner(
    inner: np.ndarray, seed: int = C.RANDOM_STATE
) -> tuple[np.ndarray, np.ndarray]:
    """Split the inner sequences in half: early stopping, and calibration.

    Using the same rows to choose the stopping epoch and to fit the calibration
    temperature makes a model look better calibrated than it is, because the
    checkpoint was selected to do well on exactly those rows. The halves are
    disjoint at sequence level, so the temperature (and the ensemble weights,
    which are fitted on the same half) see genuinely out-of-sample predictions
    for every model, deep or not.
    """
    idx = np.flatnonzero(inner)
    rng = np.random.default_rng(seed + 991)
    perm = rng.permutation(idx)
    half = len(perm) // 2
    stop = np.zeros_like(inner)
    calib = np.zeros_like(inner)
    stop[perm[:half]] = True
    calib[perm[half:]] = True
    return stop, calib


def fold_split(
    fold: np.ndarray, k: int, *, inner_frac: float = 0.10, seed: int = C.RANDOM_STATE
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Masks (fit, inner, val) for cross-validation fold `k`.

    `val` is fold k; `inner` is carved out of the remaining folds for early
    stopping and calibration.
    """
    val = fold == k
    rest = np.flatnonzero(~val)
    rng = np.random.default_rng(seed + k)
    inner_idx = rng.choice(rest, size=int(round(inner_frac * len(rest))), replace=False)
    inner = np.zeros(len(fold), bool)
    inner[inner_idx] = True
    fit = ~(val | inner)
    return fit, inner, val
