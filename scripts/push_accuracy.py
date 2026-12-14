"""Can accuracy be pushed past the submitted model's 53.5%?

Three things are tried, in rising order of how much they change the model:

1. capacity -- the selected GRU is only d_model=128/2 layers, chosen by a sweep
   that scored log loss; a larger one may be better at the argmax;
2. a sequence-local cache -- p(next) partly from the decayed counts of the
   sequence's OWN prefix, which is the classic missing component in event
   models and is only implicitly available to a recurrent state;
3. seed pooling over whichever capacity wins.

Architecture is chosen on `inner` (the early-stopping half), the cache weight on
the calibration half, and `val` is scored once per candidate and never used to
choose anything -- otherwise the comparison with the submitted 53.5% is rigged.
"""
from __future__ import annotations
import json
import sys
import time
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from eventflow import config as C
from eventflow import data as D
from eventflow.evaluate import (accuracy, apply_temperature, fit_temperature,
                                log_loss, top_k_accuracy)
from eventflow.models.neural import NeuralModel, NeuralConfig
from eventflow.models.ensemble import pool_log_probs

OUT = C.ROOT / "experiments" / "push_accuracy.json"
PROBS = C.ROOT / "artifacts" / "push_probs.npz"

d = D.load_train()
fit, inner, val = D.holdout_split(d.n_seq)
stop_seqs, calib_seqs = D.split_inner(inner)
val_rows = np.flatnonzero(d.eval_mask(val))
calib_rows = np.flatnonzero(d.eval_mask(calib_seqs))
y, y_calib = d.target[val_rows], d.target[calib_rows]
print(f"fit {fit.sum()} / inner {inner.sum()} / val {val.sum()}   "
      f"{len(val_rows):,} scored rows", flush=True)

CANDIDATES = [
    ("gru_128x2_selected", dict(kind="gru", d_model=128, n_layers=2, dropout=0.15)),
    ("gru_256x2",          dict(kind="gru", d_model=256, n_layers=2, dropout=0.15)),
    ("gru_384x3",          dict(kind="gru", d_model=384, n_layers=3, dropout=0.20)),
    ("gru_512x2",          dict(kind="gru", d_model=512, n_layers=2, dropout=0.20)),
]

results, store = {}, {}
for tag, cfg in CANDIDATES:
    t0 = time.time()
    m = NeuralModel(NeuralConfig(**cfg, seed=2210))
    m.fit(d, fit, stop_seqs)
    p_val = m.predict_proba(d, val_rows)
    p_cal = m.predict_proba(d, calib_rows)
    T = fit_temperature(p_cal, y_calib)
    pv, pc = apply_temperature(p_val, T), apply_temperature(p_cal, T)
    results[tag] = dict(
        inner=round(float(m.best_inner_), 5),        # the selection criterion
        val_log_loss=round(float(log_loss(pv, y)), 5),
        val_acc=round(float(accuracy(pv, y)), 5),
        val_top3=round(float(top_k_accuracy(pv, y, 3)), 5),
        params=int(sum(p.numel() for p in m.net.parameters())),
        seconds=round(time.time() - t0, 1),
    )
    store[f"{tag}_val"] = pv
    store[f"{tag}_calib"] = pc
    print(f"  {tag:22s} inner {m.best_inner_:.4f}  val {log_loss(pv,y):.4f}  "
          f"acc {accuracy(pv,y):.4f}  ({results[tag]['params']:,} params, "
          f"{results[tag]['seconds']:.0f}s)", flush=True)
    OUT.write_text(json.dumps(results, indent=2))

best = min(results, key=lambda k: results[k]["inner"])
print(f"\nbest by INNER loss: {best}", flush=True)

# ---- sequence-local cache -------------------------------------------------
def cache_dist(rows, half_life):
    """Decayed empirical distribution of the sequence's own prefix."""
    lam = np.log(2) / half_life
    out = np.full((len(rows), C.N_CLASSES), 1.0 / C.N_CLASSES)
    by_seq = {}
    for i, r in enumerate(rows):
        s = d.seq_index[r]
        by_seq.setdefault(s, []).append((i, r))
    for s, items in by_seq.items():
        a = d.starts[s]
        ev = d.events[a:d.ends[s]]
        for i, r in items:
            t = r - a
            if t == 0:
                continue
            w = np.exp(-lam * (t - 1 - np.arange(t)))
            c = np.bincount(ev[:t], weights=w, minlength=C.N_CLASSES)
            out[i] = (c + 0.5) / (c.sum() + 0.5 * C.N_CLASSES)
    return out

print("fitting the cache weight on the calibration half", flush=True)
cache_cal = {h: cache_dist(calib_rows, h) for h in (5, 20, 80)}
cache_val = {h: cache_dist(val_rows, h) for h in (5, 20, 80)}
grid = []
for h in cache_cal:
    for lam in (0.0, 0.02, 0.05, 0.10, 0.20):
        p = (1 - lam) * store[f"{best}_calib"] + lam * cache_cal[h]
        grid.append((log_loss(p, y_calib), h, lam))
grid.sort()
_, h_b, lam_b = grid[0]
print(f"  chosen on calib: half_life={h_b}, weight={lam_b}", flush=True)
p_cache = (1 - lam_b) * store[f"{best}_val"] + lam_b * cache_val[h_b]
results["cache_blend"] = dict(half_life=h_b, weight=lam_b,
    val_log_loss=round(float(log_loss(p_cache, y)), 5),
    val_acc=round(float(accuracy(p_cache, y)), 5),
    val_top3=round(float(top_k_accuracy(p_cache, y, 3)), 5))
print(f"  cache blend: val {log_loss(p_cache,y):.4f}  acc {accuracy(p_cache,y):.4f}", flush=True)
OUT.write_text(json.dumps(results, indent=2))

# ---- pool the winning capacity over seeds ---------------------------------
cfg = dict(CANDIDATES)[best]
pv_all, pc_all = [store[f"{best}_val"]], [store[f"{best}_calib"]]
for s in (7, 1234, 99, 404):
    m = NeuralModel(NeuralConfig(**cfg, seed=s))
    m.fit(d, fit, stop_seqs)
    pc = m.predict_proba(d, calib_rows)
    T = fit_temperature(pc, y_calib)
    pv_all.append(apply_temperature(m.predict_proba(d, val_rows), T))
    pc_all.append(apply_temperature(pc, T))
    print(f"  seed {s}: {log_loss(pv_all[-1], y):.4f}", flush=True)

pool_v, pool_c = pool_log_probs(pv_all), pool_log_probs(pc_all)
results["pool"] = dict(n_seeds=len(pv_all), arch=best,
    val_log_loss=round(float(log_loss(pool_v, y)), 5),
    val_acc=round(float(accuracy(pool_v, y)), 5),
    val_top3=round(float(top_k_accuracy(pool_v, y, 3)), 5))
print(f"\n  {len(pv_all)}-seed pool: val {log_loss(pool_v,y):.4f}  "
      f"acc {accuracy(pool_v,y):.4f}", flush=True)

grid = []
for h in cache_cal:
    for lam in (0.0, 0.02, 0.05, 0.10, 0.20):
        grid.append((log_loss((1-lam)*pool_c + lam*cache_cal[h], y_calib), h, lam))
grid.sort()
_, h_b, lam_b = grid[0]
p_best = (1 - lam_b) * pool_v + lam_b * cache_val[h_b]
results["pool_plus_cache"] = dict(half_life=h_b, weight=lam_b,
    val_log_loss=round(float(log_loss(p_best, y)), 5),
    val_acc=round(float(accuracy(p_best, y)), 5),
    val_top3=round(float(top_k_accuracy(p_best, y, 3)), 5))
print(f"  pool + cache: val {log_loss(p_best,y):.4f}  acc {accuracy(p_best,y):.4f}", flush=True)

# how confident would a model have to be to reach 90%?
results["confidence"] = dict(
    mean_max_prob=round(float(pool_v.max(1).mean()), 5),
    frac_rows_over_90pct_confident=round(float((pool_v.max(1) > 0.9).mean()), 5),
    oracle_top3=round(float(top_k_accuracy(pool_v, y, 3)), 5))
print(f"\n  mean top probability {pool_v.max(1).mean():.4f} "
      f"against accuracy {accuracy(pool_v,y):.4f} -- for a calibrated model the "
      f"two agree, so accuracy can only rise if confidence does)", flush=True)
OUT.write_text(json.dumps(results, indent=2))
PROBS.parent.mkdir(parents=True, exist_ok=True)     # artifacts/ is git-ignored
np.savez_compressed(PROBS, pool=pool_v, y=y)
print(f"\nwrote {C.rel(OUT)}", flush=True)
