"""Quantify what the evaluation protocol is worth.

The provided template scores every position of every sequence. The test set
only ever asks about events at index >= 90. Scoring positions the test set does
not contain mixes in much harder early predictions, so a number produced that
way cannot be compared with a test score. This script measures the size of that
difference with one fixed model, and writes it to
`experiments/protocol_effect.json` for the report to cite.

    PYTHONPATH=. python3 scripts/protocol_effect.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eventflow import config as C          # noqa: E402
from eventflow import data as D            # noqa: E402
from eventflow.evaluate import log_loss    # noqa: E402
from eventflow.models import NGramModel    # noqa: E402

dataset = D.load_train()
fit, inner, val = D.holdout_split(dataset.n_seq)
sel = json.loads((C.RESULTS_CSV.parent / "selected_config.json").read_text())
model = NGramModel(sel["ngram_order"], sel["ngram_alpha"]).fit(dataset, dataset.train_mask(fit))

out = {"model": f"ngram order {sel['ngram_order']}, alpha {sel['ngram_alpha']}"}
for min_pos in (0, 10, 30, 60, 90):
    rows = np.flatnonzero(dataset.eval_mask(val, min_pos=min_pos))
    out[f"min_pos_{min_pos}"] = {
        "n_eval": int(len(rows)),
        "log_loss": round(float(log_loss(model.predict_proba(dataset, rows),
                                        dataset.target[rows])), 5),
    }
    print(f"  positions >= {min_pos:3d}: {len(rows):7,d} rows   "
          f"log loss {out[f'min_pos_{min_pos}']['log_loss']:.4f}")

# Also: how much of the loss sits in the first 90 positions the test never asks about.
early = np.flatnonzero(dataset.eval_mask(val, min_pos=0) & (dataset.pos + 1 < 90))
out["first_90_positions"] = {
    "n_eval": int(len(early)),
    "log_loss": round(float(log_loss(model.predict_proba(dataset, early),
                                     dataset.target[early])), 5),
}
print(f"  positions <  90: {len(early):7,d} rows   "
      f"log loss {out['first_90_positions']['log_loss']:.4f}")

path = C.RESULTS_CSV.parent / "protocol_effect.json"
path.write_text(json.dumps(out, indent=2))
print(f"\nwrote {C.rel(path)}")
