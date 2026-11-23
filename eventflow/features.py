"""Causal feature construction for the tabular (gradient-boosting) model.

Every feature is a function of the current row and earlier rows of the same
sequence only. There is no fitted state here at all -- the features are
deterministic transforms -- which removes a whole class of leakage bugs. The
only statistics that are fitted (class priors, smoothing, calibration) live in
the model classes and see training-fold rows only.

Feature groups can be switched on and off through `FeatureSpec`, which is what
the one-factor-at-a-time ablations in `experiments/` use.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from . import config as C
from .data import SequenceData


@dataclass
class FeatureSpec:
    """Switches controlling which feature groups are built."""

    n_lags: int = 16                       # how many previous events to expose
    use_run_length: bool = True            # current repeat-run structure
    use_cumulative: bool = True            # class frequencies over the prefix
    use_decayed: bool = True               # exponentially-decayed class counts
    decay_half_lives: tuple[int, ...] = (10, 35)
    use_time_since: bool = True            # events/time since each class last seen
    use_gaps: bool = True                  # inter-event timing
    use_position: bool = True              # position and elapsed time
    use_severity: bool = True
    use_sensors: bool = False              # measured to be unhelpful; see report
    use_sensor_dynamics: bool = False      # deltas and backward rolling means
    use_uninformative_sensors: bool = False  # telemetry_ch_*, ambient_index
    use_missing_indicators: bool = False
    # Candidate groups from the data audit. All default to off: each has to
    # beat the measured run-to-run spread before it is allowed into the model.
    use_pair: bool = False                 # (previous, current) event as one category
    use_prefix_summary: bool = False       # modal class, entropy, recent variety
    use_recurrence: bool = False           # events since the current type last occurred
    use_local_successors: bool = False     # what followed this event earlier in this sequence
    use_clock: bool = False                # cyclic encodings of the timestamp

    def name(self) -> str:
        on = [k for k, v in asdict(self).items() if v is True]
        return f"lags{self.n_lags}+" + "+".join(sorted(x.replace("use_", "") for x in on))


# ------------------------------------------------------------------ helpers --
def _lag(values: np.ndarray, k: int, pos: np.ndarray, fill: float) -> np.ndarray:
    """Value from `k` rows back, or `fill` when that row is in another sequence."""
    out = np.full(len(values), fill, np.float64)
    ok = pos >= k
    idx = np.flatnonzero(ok)
    out[idx] = values[idx - k]
    return out


def _decayed_counts(onehot: np.ndarray, data: SequenceData, half_life: float) -> np.ndarray:
    """Exponentially-decayed class counts, reset at every sequence boundary.

    Computed as a single IIR filter over the whole column and then corrected
    per sequence, which is exact because the recursion is linear:
        r_t = d * r_{t-1} + x_t
    so subtracting d^(t - start + 1) * r_{start-1} removes the contribution
    carried over from the previous sequence.
    """
    d = 0.5 ** (1.0 / half_life)
    r = lfilter([1.0], [1.0, -d], onehot, axis=0)
    # state carried in from the row before each sequence started
    prev = r[np.repeat(data.starts, data.lengths) - 1].copy()
    # the very first sequence has no predecessor (index -1 would wrap around)
    prev[data.seq_index == 0] = 0.0
    return r - (d ** (data.pos + 1))[:, None] * prev


def _time_since_each_class(data: SequenceData) -> tuple[np.ndarray, np.ndarray]:
    """For every class: events since, and time since, it last occurred.

    -1 marks "not yet seen in this sequence".
    """
    n, K = data.n_rows, C.N_CLASSES
    row = np.arange(n)
    seq_start = np.repeat(data.starts, data.lengths)
    events_since = np.full((n, K), -1.0)
    time_since = np.full((n, K), -1.0)
    for k in range(K):
        occ = np.where(data.events == k, row, -1)
        last = np.maximum.accumulate(occ)
        last = np.where(last < seq_start, -1, last)
        seen = last >= 0
        events_since[seen, k] = row[seen] - last[seen]
        time_since[seen, k] = data.timestamp[seen] - data.timestamp[last[seen]]
    return events_since, time_since


def _run_length(data: SequenceData) -> np.ndarray:
    """Length of the current run of identical consecutive events (>= 1)."""
    same = np.r_[False, data.events[1:] == data.events[:-1]]
    same[data.starts] = False
    idx = np.arange(data.n_rows)
    # index of the row that started the current run
    run_start = np.maximum.accumulate(np.where(~same, idx, -1))
    return (idx - run_start + 1).astype(np.float64)


def _backward_rolling_mean(values: np.ndarray, data: SequenceData, window: int) -> np.ndarray:
    """Mean of the last `window` values within the sequence, current row included."""
    filled = np.nan_to_num(values, nan=0.0)
    valid = (~np.isnan(values)).astype(np.float64)
    cs = np.r_[0.0, np.cumsum(filled)]
    cv = np.r_[0.0, np.cumsum(valid)]
    idx = np.arange(data.n_rows)
    seq_start = np.repeat(data.starts, data.lengths)
    lo = np.maximum(seq_start, idx - window + 1)
    num = cs[idx + 1] - cs[lo]
    den = cv[idx + 1] - cv[lo]
    return np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)


# -------------------------------------------------------------------- main --
def _local_history(data: SequenceData) -> dict[str, np.ndarray]:
    """Sequence-local recurrence and successor statistics.

    For the row holding event `e` at position `t`, using only rows 0..t:

    * `recur_gap`     events since `e` previously occurred (-1 if it has not);
    * `n_prior`       how many times `e` occurred before this row;
    * `last_succ`     the event that followed the most recent earlier `e`
                      (K if there is none) -- a one-item bigram cache;
    * `succ`          the distribution of events that followed earlier
                      occurrences of `e` in this sequence, or uniform.

    The pair (e_{t-1}, e_t) is complete at row t, so it is counted before the
    row is read; the pair (e_t, e_{t+1}) is the target and is never touched.
    """
    K = C.N_CLASSES
    n = data.n_rows
    recur = np.full(n, -1.0)
    n_prior = np.zeros(n)
    last_succ = np.full(n, float(K))
    succ = np.full((n, K), 1.0 / K)
    for s in range(data.n_seq):
        a, b = int(data.starts[s]), int(data.ends[s])
        ev = data.events[a:b]
        M = np.zeros((K, K))
        last_pos = np.full(K, -1)
        last_follow = np.full(K, K)
        seen = np.zeros(K)
        for t in range(b - a):
            e = ev[t]
            if t > 0:
                M[ev[t - 1], e] += 1.0
                last_follow[ev[t - 1]] = e
            r = a + t
            if last_pos[e] >= 0:
                recur[r] = t - last_pos[e]
            n_prior[r] = seen[e]
            last_succ[r] = last_follow[e]
            tot = M[e].sum()
            if tot > 0:
                succ[r] = M[e] / tot
            last_pos[e] = t
            seen[e] += 1.0
    return {"recur_gap": recur, "n_prior": n_prior, "last_succ": last_succ, "succ": succ}


def build_features(data: SequenceData, spec: FeatureSpec) -> tuple[pd.DataFrame, list[str]]:
    """Build the causal feature table. Returns (frame, categorical_column_names)."""
    n, K = data.n_rows, C.N_CLASSES
    pos = data.pos
    cols: dict[str, np.ndarray] = {}
    categorical: list[str] = []

    # --- previous events -----------------------------------------------------
    # e1 is the current event, e2 the one before it, and so on. K marks
    # "before the start of the sequence" and is a legitimate category.
    ev = data.events.astype(np.float64)
    for k in range(1, spec.n_lags + 1):
        name = f"e{k}"
        cols[name] = _lag(ev, k - 1, pos, fill=float(K))
        categorical.append(name)

    if spec.use_run_length:
        # `run_event` would duplicate `e1` exactly, so only the length is added.
        cols["run_length"] = _run_length(data)

    # --- aggregate history ---------------------------------------------------
    onehot = np.zeros((n, K), np.float64)
    onehot[np.arange(n), data.events] = 1.0

    if spec.use_cumulative:
        cum = np.cumsum(onehot, axis=0)
        base = cum[np.repeat(data.starts, data.lengths)] - onehot[np.repeat(data.starts, data.lengths)]
        frac = (cum - base) / (pos + 1)[:, None]
        for k in range(K):
            cols[f"cumfrac_{C.EVENT_CLASSES[k]}"] = frac[:, k]

    if spec.use_decayed:
        for hl in spec.decay_half_lives:
            dec = _decayed_counts(onehot, data, hl)
            dec = dec / np.maximum(dec.sum(axis=1, keepdims=True), 1e-9)
            for k in range(K):
                cols[f"decay{hl}_{C.EVENT_CLASSES[k]}"] = dec[:, k]

    if spec.use_time_since:
        ev_since, t_since = _time_since_each_class(data)
        for k in range(K):
            cols[f"nsince_{C.EVENT_CLASSES[k]}"] = ev_since[:, k]
            cols[f"tsince_{C.EVENT_CLASSES[k]}"] = t_since[:, k]

    # --- timing --------------------------------------------------------------
    if spec.use_gaps:
        for k in range(1, 4):
            cols[f"gap{k}"] = _lag(data.gap, k - 1, pos, fill=np.nan)
        cols["log_gap1"] = np.log(np.clip(cols["gap1"], 1e-3, None))
        # Mean elapsed time per event so far. At pos 0 this is the first
        # timestamp rather than a gap, which is harmless: the first timestamp
        # has the same range as a gap, and position 0 is never scored.
        mean_gap = data.timestamp / np.maximum(pos, 1)
        cols["mean_gap"] = mean_gap
        cols["gap_ratio"] = cols["gap1"] / np.maximum(mean_gap, 1e-9)
        cols["gap_roll5"] = _backward_rolling_mean(data.gap, data, 5)

    if spec.use_position:
        cols["pos"] = pos.astype(np.float64)
        cols["elapsed"] = data.timestamp

    if spec.use_severity:
        sev = data.severity.astype(np.float64)
        for k in range(1, 4):
            name = f"sev{k}"
            cols[name] = _lag(sev, k - 1, pos, fill=-1.0)
            categorical.append(name)
        cols["sev_roll10"] = _backward_rolling_mean(sev, data, 10)

    # --- candidate groups from the data audit --------------------------------
    if spec.use_pair:
        # Trees split on one categorical at a time, so the exact (previous,
        # current) combination costs two levels of depth; here it is one split.
        e_prev = _lag(ev, 1, pos, fill=float(K))
        cols["pair"] = e_prev * (K + 1) + ev
        categorical.append("pair")

    if spec.use_prefix_summary:
        cum = np.cumsum(onehot, axis=0)
        first = np.repeat(data.starts, data.lengths)
        counts = cum - (cum[first] - onehot[first])          # inclusive prefix counts
        cols["prefix_mode"] = counts.argmax(axis=1).astype(np.float64)
        categorical.append("prefix_mode")
        frac = counts / counts.sum(axis=1, keepdims=True)
        cols["prefix_entropy"] = -(frac * np.log(np.clip(frac, 1e-12, None))).sum(axis=1)
        window = counts.copy()
        idx = np.flatnonzero(pos >= 10)
        window[idx] -= counts[idx - 10]
        cols["distinct_last10"] = (window > 0).sum(axis=1).astype(np.float64)

    if spec.use_recurrence or spec.use_local_successors:
        local = _local_history(data)
        if spec.use_recurrence:
            cols["recur_gap"] = local["recur_gap"]
            cols["n_prior"] = local["n_prior"]
        if spec.use_local_successors:
            cols["last_succ"] = local["last_succ"]
            categorical.append("last_succ")
            for k in range(K):
                cols[f"succ_{C.EVENT_CLASSES[k]}"] = local["succ"][:, k]

    if spec.use_clock:
        for period in (24.0, 168.0):
            ang = 2 * np.pi * (data.timestamp % period) / period
            cols[f"clock_sin_{int(period)}"] = np.sin(ang)
            cols[f"clock_cos_{int(period)}"] = np.cos(ang)

    # --- sensors (off by default: measured to be unhelpful) -----------------
    if spec.use_sensors:
        wanted = list(C.SENSORS_INFORMATIVE)
        if spec.use_uninformative_sensors:
            wanted += C.SENSORS_UNINFORMATIVE
        for name in wanted:
            if name not in data.sensor_names:
                continue
            v = data.sensors[:, data.sensor_names.index(name)]
            cols[name] = v
            if spec.use_sensor_dynamics:
                cols[f"{name}_d1"] = v - _lag(v, 1, pos, fill=np.nan)
                cols[f"{name}_roll5"] = _backward_rolling_mean(v, data, 5)
            if spec.use_missing_indicators:
                cols[f"{name}_isna"] = np.isnan(v).astype(np.float64)

    frame = pd.DataFrame(cols)
    categorical = [c for c in categorical if c in frame.columns]
    return frame, categorical


# Named specs used by the experiment grid -------------------------------------
SPECS: dict[str, FeatureSpec] = {
    "full": FeatureSpec(),
    "events_only": FeatureSpec(
        use_cumulative=False, use_decayed=False, use_time_since=False,
        use_gaps=False, use_position=False, use_severity=False, use_run_length=False,
    ),
    "no_aggregate": FeatureSpec(use_cumulative=False, use_decayed=False, use_time_since=False),
    "no_time": FeatureSpec(use_gaps=False, use_position=False),
    "no_severity": FeatureSpec(use_severity=False),
    "with_sensors": FeatureSpec(use_sensors=True, use_sensor_dynamics=True),
    "with_decoys": FeatureSpec(
        use_sensors=True, use_sensor_dynamics=True,
        use_uninformative_sensors=True, use_missing_indicators=True,
    ),
    "plus_pair": FeatureSpec(use_pair=True),
    "plus_prefix_summary": FeatureSpec(use_prefix_summary=True),
    "plus_recurrence": FeatureSpec(use_recurrence=True),
    "plus_local_successors": FeatureSpec(use_local_successors=True),
    "plus_clock": FeatureSpec(use_clock=True),
    "plus_all_candidates": FeatureSpec(
        use_pair=True, use_prefix_summary=True, use_recurrence=True,
        use_local_successors=True,
    ),
    "lags4": FeatureSpec(n_lags=4),
    "lags8": FeatureSpec(n_lags=8),
    "lags32": FeatureSpec(n_lags=32),
}
