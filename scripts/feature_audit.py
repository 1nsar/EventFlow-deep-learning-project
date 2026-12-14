"""Do the candidate feature groups from the data audit earn their place?

Each group is added on its own to the reference tabular configuration -- the
one whose run-to-run spread was measured as 1.4882 +/- 0.0008 -- and fitted with
two random states. A group is only worth keeping if its gain clears twice that
spread (0.0016); below that it has not been shown to do anything, which is the
same rule the sensor columns were held to.

Recorded as the A11 series in experiments/results.csv.
"""
from __future__ import annotations
import json
import sys
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from eventflow import config as C
from eventflow import data as D
from eventflow.evaluate import apply_temperature, log_loss
from eventflow.experiment import run_experiment
from eventflow.features import SPECS
from eventflow.models.gbm import GBMModel, StackedGBMModel

GBM_SAMPLE = 400_000
STATES = (2210, 7)
KW = dict(max_iter=500, learning_rate=0.06, max_train_rows=GBM_SAMPLE)

d = D.load_train()
fit, inner, val = D.holdout_split(d.n_seq)
_, calib_seqs = D.split_inner(inner)
calib_rows = np.flatnonzero(d.eval_mask(calib_seqs))
y_calib = d.target[calib_rows]

VARIANTS = [
    ("reference",             lambda st: GBMModel(SPECS["full"], random_state=st, **KW)),
    ("plus_pair",             lambda st: GBMModel(SPECS["plus_pair"], random_state=st, **KW)),
    ("plus_prefix_summary",   lambda st: GBMModel(SPECS["plus_prefix_summary"], random_state=st, **KW)),
    ("plus_recurrence",       lambda st: GBMModel(SPECS["plus_recurrence"], random_state=st, **KW)),
    ("plus_local_successors", lambda st: GBMModel(SPECS["plus_local_successors"], random_state=st, **KW)),
    ("plus_clock",            lambda st: GBMModel(SPECS["plus_clock"], random_state=st, **KW)),
    ("plus_ngram_stack",      lambda st: StackedGBMModel(SPECS["full"], random_state=st, **KW)),
    ("plus_all_and_stack",    lambda st: StackedGBMModel(SPECS["plus_all_candidates"], random_state=st, **KW)),
]

out = {}
for tag, make in VARIANTS:
    rows = []
    for st in STATES:
        model = make(st)
        res = run_experiment(f"A11_feat_{tag}", model, d, fit, inner, val, seed=st,
                             config={"variant": tag, "random_state": st, **KW})
        calib = log_loss(apply_temperature(model.predict_proba(d, calib_rows),
                                           res.temperature), y_calib)
        rows.append((res.log_loss, res.accuracy, float(calib)))
    a = np.array(rows)
    out[tag] = dict(val_log_loss=round(float(a[:, 0].mean()), 5),
                    val_acc=round(float(a[:, 1].mean()), 5),
                    calib_log_loss=round(float(a[:, 2].mean()), 5),
                    per_state=[[round(float(v), 5) for v in r] for r in rows])
    ref = out["reference"]
    print(f"  => {tag:22s} val {out[tag]['val_log_loss']:.4f} "
          f"({out[tag]['val_log_loss'] - ref['val_log_loss']:+.4f})  "
          f"acc {out[tag]['val_acc']:.4f} ({out[tag]['val_acc'] - ref['val_acc']:+.4f})  "
          f"calib-half {out[tag]['calib_log_loss']:.4f}", flush=True)
    (C.ROOT / "experiments" / "feature_audit.json").write_text(json.dumps(out, indent=2))

print("\nA gain is only real if it clears 0.0016 (twice the measured spread).")
