"""Uniform fit/evaluate/record harness.

Every number that appears in the report is produced by `run_experiment` and
appended to `experiments/results.csv`, so each claim in the write-up can be
traced back to a row with its configuration, fold and seed.

The protocol is identical for every model:

    fit on `fit` sequences
      -> fit the calibration temperature on `inner` sequences
        -> score the `val` sequences at evaluation positions

`inner` exists so that early stopping and calibration never touch the
sequences the reported number comes from.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config as C
from .data import SequenceData
from .evaluate import (
    accuracy,
    apply_temperature,
    expected_calibration_error,
    fit_temperature,
    log_loss,
    top_k_accuracy,
)


def _device_name(model=None) -> str:
    """Hardware the run used. Log losses are not bit-identical across backends,
    so a number is only reproducible together with this.

    A model that pins its own device is asked first. Reporting the machine's
    default instead would have mislabelled the one row in this project whose
    whole purpose is which backend produced it: an LSTM fitted deliberately on
    the CPU, because the Metal kernel returns a wrong answer.
    """
    # `NeuralModel.device` is the resolved torch device, set when the model is
    # built; `cfg.device` may still be the literal "auto", which says nothing.
    resolved = getattr(model, "device", None)
    if resolved is not None:
        return str(resolved).split(":")[0] if str(resolved) != "auto" else "cpu"
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return f"cuda:{torch.cuda.get_device_name(0)}"
    except Exception:
        pass
    return "cpu"


def _code_version() -> str:
    """Short git revision, so a result row points at the code that produced it.

    Without this, re-running a stage after a code change silently blends old
    and new runs into one mean.
    """
    import subprocess

    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=C.ROOT, capture_output=True, text=True, timeout=5,
        )
        rev = out.stdout.strip() or "nogit"
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=C.ROOT, capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        return rev + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


@dataclass
class ExperimentResult:
    name: str
    model: str
    fold: int
    seed: int
    n_eval: int
    log_loss_raw: float
    log_loss: float          # after temperature calibration -- the headline number
    temperature: float
    accuracy: float
    top3_accuracy: float
    ece: float
    fit_seconds: float
    config: str
    # Provenance. Defaulted so that a new call site cannot forget them and
    # crash a stage after hours of fitting -- which is exactly what happened
    # once, losing four of five cross-validation folds.
    device: str = field(default_factory=lambda: _device_name())
    code_version: str = field(default_factory=lambda: _code_version())
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def to_row(self) -> dict:
        return asdict(self)


def log_result(result: ExperimentResult, path=None) -> None:
    path = path or C.RESULTS_CSV
    path.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([result.to_row()])
    if path.exists():
        # Append in the existing header's column order. Appending a differently
        # ordered row would silently shift every value into the wrong column.
        with path.open() as fh:
            cols = fh.readline().strip().split(",")
        missing = [c for c in cols if c not in row.columns]
        extra = [c for c in row.columns if c not in cols]
        if missing or extra:
            raise ValueError(
                f"{path.name} has a different schema: missing {missing}, extra {extra}. "
                "Move the old log aside rather than mixing schemas."
            )
        row = row[cols]
        row.to_csv(path, mode="a", header=False, index=False)
    else:
        row.to_csv(path, index=False)


# ------------------------------------------------------------- adapters ----
def fit_model(model, data: SequenceData, fit_seqs: np.ndarray, inner_seqs: np.ndarray, **kw):
    """Fit any of the project's models through one call signature."""
    from .models.neural import NeuralModel
    from .models.ngram import NGramModel

    if isinstance(model, NeuralModel):
        return model.fit(data, fit_seqs, inner_seqs, **kw)
    if isinstance(model, NGramModel):
        return model.fit(data, data.train_mask(fit_seqs))
    # GBM and anything else taking row masks
    return model.fit(data, data.train_mask(fit_seqs), data.train_mask(inner_seqs))


def run_experiment(
    name: str,
    model,
    data: SequenceData,
    fit_seqs: np.ndarray,
    inner_seqs: np.ndarray,
    val_seqs: np.ndarray,
    *,
    fold: int = 0,
    seed: int = C.RANDOM_STATE,
    config: dict | None = None,
    calibrate: bool = True,
    record: bool = True,
    verbose: bool = True,
    return_probs: bool = False,
):
    """Fit, calibrate, score and record one configuration."""
    from .data import split_inner

    # Early stopping and calibration use disjoint halves of the inner split, so
    # the temperature is fitted on predictions the checkpoint was not selected on.
    # The halves are a property of the protocol, not of the model, so they are
    # drawn with the fixed protocol seed rather than the model's seed: otherwise
    # two seeds of the same architecture would stop on different halves, and
    # pooling them would fit the pool on rows that some member stopped on.
    stop_seqs, calib_seqs = split_inner(inner_seqs, seed=C.RANDOM_STATE)

    t0 = time.time()
    fit_model(model, data, fit_seqs, stop_seqs)
    fit_seconds = time.time() - t0

    val_rows = np.flatnonzero(data.eval_mask(val_seqs))
    y_val = data.target[val_rows]
    p_val = model.predict_proba(data, val_rows)

    temperature = 1.0
    if calibrate:
        calib_rows = np.flatnonzero(data.eval_mask(calib_seqs))
        if len(calib_rows) > 0:
            p_calib = model.predict_proba(data, calib_rows)
            temperature = fit_temperature(p_calib, data.target[calib_rows])

    raw = log_loss(p_val, y_val)
    p_cal = apply_temperature(p_val, temperature) if calibrate else p_val
    final = log_loss(p_cal, y_val)

    result = ExperimentResult(
        name=name,
        model=type(model).__name__,
        fold=fold,
        seed=seed,
        n_eval=len(val_rows),
        log_loss_raw=round(raw, 5),
        log_loss=round(final, 5),
        temperature=round(temperature, 4),
        accuracy=round(accuracy(p_cal, y_val), 5),
        top3_accuracy=round(top_k_accuracy(p_cal, y_val, 3), 5),
        ece=round(expected_calibration_error(p_cal, y_val), 5),
        fit_seconds=round(fit_seconds, 1),
        config=json.dumps(config or {}, sort_keys=True),
        device=_device_name(model),
        code_version=_code_version(),
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    if record:
        log_result(result)
    if verbose:
        print(
            f"  {name:46s} log loss {final:.4f} (raw {raw:.4f}, T={temperature:.3f})"
            f"  acc {result.accuracy:.3f}  [{fit_seconds:.0f}s]",
            flush=True,
        )
    if return_probs:
        return result, p_cal, val_rows
    return result


def summarise(path=None) -> pd.DataFrame:
    """Mean and spread of every experiment name in the log.

    Re-running a stage appends rows rather than replacing them, so the same
    (name, fold, seed) can appear more than once -- for instance a fold logged
    by a run that later crashed, then logged again by the completed run. Only
    the most recent of each counts, which is also what
    `scripts/make_report_tables.py` does; without this the summary would report
    six folds where the report reports five.
    """
    path = path or C.RESULTS_CSV
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df = df.sort_values("timestamp").drop_duplicates(["name", "fold", "seed"],
                                                     keep="last")
    g = df.groupby("name")["log_loss"]
    out = pd.DataFrame(
        {
            "runs": g.size(),
            "log_loss_mean": g.mean().round(4),
            "log_loss_std": g.std().round(4),
            "log_loss_min": g.min().round(4),
        }
    )
    return out.sort_values("log_loss_mean")
