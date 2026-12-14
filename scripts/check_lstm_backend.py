"""Why the LSTM arm looks so much worse than the GRU arm.

In the architecture ablation the LSTM reached a training loss close to the
GRU's while its held-back loss stayed about 0.15 nats above the GRU's from the
first epoch on -- a pattern that does not look like overfitting at equal capacity. This
script fits the same configuration twice, once on the GPU backend and once on
the CPU, with the same seed, and prints both learning curves. If the two
disagree, the number belongs to the backend and not to the architecture.

The reported comparison is Metal (MPS) against the CPU. On a machine without
MPS the script compares CUDA against the CPU instead, and with no accelerator
at all it fits the CPU arms alone and says so; it never stops the pipeline.

    PYTHONPATH=. python3 scripts/check_lstm_backend.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eventflow import config as C          # noqa: E402
from eventflow import data as D            # noqa: E402
from eventflow.models.neural import NeuralConfig, NeuralModel  # noqa: E402

if torch.backends.mps.is_available():
    devices = ("mps", "cpu")
elif torch.cuda.is_available():
    devices = ("cuda", "cpu")
else:
    devices = ("cpu",)
    print("no accelerator on this machine: fitting the CPU arms only, so the "
          "backend comparison in the report cannot be reproduced here")

dataset = D.load_train()
fit, inner, val = D.holdout_split(dataset.n_seq)
out = {}
for kind in ("lstm", "gru"):
    for device in devices:
        cfg = NeuralConfig(kind=kind, d_model=256, n_layers=2, max_epochs=6,
                           device=device, seed=C.RANDOM_STATE)
        print(f"\n=== {kind} on {device} ===", flush=True)
        model = NeuralModel(cfg).fit(dataset, fit, inner, verbose=True)
        out[f"{kind}_{device}"] = {
            "curve": [round(float(h["inner_log_loss"]), 5) for h in model.history_],
            "best_inner": round(float(model.best_inner_), 5),
            "best_epoch": int(model.best_epoch_),
        }
        print(f"  best inner {model.best_inner_:.4f} at epoch {model.best_epoch_}")

path = C.RESULTS_CSV.parent / "lstm_backend_check.json"
path.write_text(json.dumps(out, indent=2))
print(f"\nwrote {C.rel(path)}")
for k, v in out.items():
    print(f"  {k:14s} {v}")
