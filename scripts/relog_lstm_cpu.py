"""Re-run the LSTM architecture ablation on the CPU backend and log it.

The original `A6_arch_lstm` row was produced on the Metal (MPS) backend and is
not trustworthy: `scripts/check_lstm_backend.py` shows the same configuration
and seed reaching 1.6100 on MPS and 1.4663 on CPU, while the GRU reaches 1.4658
on both. The discrepancy therefore belongs to the backend's LSTM kernel, not to
the architecture. This script produces the row the ablation table should use.

    PYTHONPATH=. python3 scripts/relog_lstm_cpu.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eventflow import data as D                                  # noqa: E402
from eventflow.experiment import run_experiment                  # noqa: E402
from eventflow.models.neural import NeuralConfig, NeuralModel    # noqa: E402

dataset = D.load_train()
fit, inner, val = D.holdout_split(dataset.n_seq)
cfg = NeuralConfig(kind="lstm", d_model=224, n_layers=2, device="cpu")
run_experiment("A6_arch_lstm_cpu", NeuralModel(cfg), dataset, fit, inner, val,
               config={"ablation": "A6", "arch": "lstm", "backend": "cpu"})
