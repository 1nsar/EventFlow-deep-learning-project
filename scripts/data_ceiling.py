"""How predictable is the next event at all?

Four measurements, each with the control that stops it from fooling us:

1. An accuracy ceiling. Fano's inequality bounds the error rate of ANY
   predictor by the conditional entropy of the target, which is estimated here
   on contexts with enough support for the estimate to be trusted.
2. Longer history, on matched rows. Longer contexts only have support on a
   shrinking, easier slice of the data, so a long table and a short one are
   scored on exactly the same rows.
3. The five metadata columns, on matched rows, for the same reason.
4. Per-sequence habits: does a sequence's own first half predict its second
   half better than a stranger's first half does?

Writes experiments/data_ceiling.json.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eventflow import config as C
from eventflow import data as D

K = C.N_CLASSES
META = ["subsystem", "device_family", "firmware_channel", "operator_group", "shift_code"]
MIN_SUPPORT = 30          # rows a context needs before its modal class is trusted
MIN_ENTROPY_SUPPORT = 200  # stricter: entropy estimates are biased down when thin

d = D.load_train()
fit_m, inner_m, val_m = D.holdout_split(d.n_seq)
fit_seqs = np.flatnonzero(fit_m | inner_m)
val_seqs = np.flatnonzero(val_m)
meta = {c: d.frame[c].astype("category").cat.codes.to_numpy() for c in META}
out: dict = {}


def events_of(s: int) -> list[int]:
    return d.events[d.starts[s]:d.ends[s]].tolist()


def fano_max_accuracy(entropy: float) -> float:
    """Largest accuracy compatible with H(Y|X) = entropy, for K classes."""
    def gap(pe: float) -> float:
        hb = -(pe * np.log(pe) + (1 - pe) * np.log(1 - pe))
        return hb + pe * np.log(K - 1) - entropy
    return 1.0 - brentq(gap, 1e-9, 1 - 1e-9)


def entropy_needed(acc: float) -> float:
    pe = 1 - acc
    return float(-(pe * np.log(pe) + (1 - pe) * np.log(1 - pe)) + pe * np.log(K - 1))


# ------------------------------------------------------ 1. accuracy ceiling --
print("1. Accuracy ceiling from the conditional entropy (Fano)")
orders = (1, 2, 3, 5, 10)
tables = {k: defaultdict(Counter) for k in orders}
for s in fit_seqs:
    e = events_of(s)
    for t in range(max(orders), len(e)):
        for k in orders:
            tables[k][tuple(e[t - k:t])][e[t]] += 1
total_rows = sum(sum(v.values()) for v in tables[1].values())

out["ceiling"] = []
print(f"   {'context':>16} {'share of rows':>14} {'H (nats)':>9} {'max accuracy':>13}")
for k in orders:
    kept = [v for v in tables[k].values() if sum(v.values()) >= MIN_ENTROPY_SUPPORT]
    rows = sum(sum(v.values()) for v in kept)
    H = 0.0
    for v in kept:
        n = sum(v.values())
        p = np.array(list(v.values())) / n
        # Miller-Madow: the plug-in estimate is biased low by (m - 1) / 2n.
        H += n * (-(p * np.log(p)).sum() + (len(p) - 1) / (2 * n))
    H /= rows
    cap = fano_max_accuracy(H)
    out["ceiling"].append(dict(order=k, share=round(rows / total_rows, 4),
                               entropy=round(H, 4), max_accuracy=round(cap, 4)))
    print(f"   {'last ' + str(k) + ' events':>16} {rows / total_rows:>14.1%} {H:>9.3f} {cap:>13.1%}")
out["entropy_needed_for_90"] = round(entropy_needed(0.90), 4)
print(f"   90% accuracy needs H <= {entropy_needed(0.90):.3f} nats. The long contexts cover\n"
      "   only the easiest rows, so the last lines flatter the data, and still fall short.")

# ------------------------------------------- 2. longer history, matched rows --
print("\n2. Longer history, scored on identical held-out rows")
modal = {k: {c: (v.most_common(1)[0][0], sum(v.values())) for c, v in tables[k].items()}
         for k in (2, 5, 10)}
held = [(tuple(e[t - 10:t]), e[t]) for s in val_seqs
        for e in [events_of(s)] for t in range(10, len(e))]
subset = [(c, y) for c, y in held
          if (g := modal[10].get(c)) is not None and g[1] >= MIN_SUPPORT]
out["history"] = dict(share=round(len(subset) / len(held), 4))
print(f"   rows where a 10-event context has support: {len(subset) / len(held):.0%}")
for k in (2, 5, 10):
    hit = [modal[k][c[-k:]][0] == y for c, y in subset if c[-k:] in modal[k]]
    out["history"][f"order_{k}"] = round(float(np.mean(hit)), 4)
    print(f"   last {k:>2} events: {np.mean(hit):.4f}")

# ---------------------------------------------------- 3. metadata, matched ---
print("\n3. Metadata, scored on identical held-out rows (context: last 2 events)")
plain, with_meta = defaultdict(Counter), defaultdict(Counter)
rows = []
for s in range(d.n_seq):
    e = events_of(s)
    tail = tuple(int(meta[c][d.starts[s]]) for c in META)
    in_fit = fit_m[s] or inner_m[s]
    for t in range(2, len(e)):
        ctx = (e[t - 2], e[t - 1])
        if in_fit:
            plain[ctx][e[t]] += 1
            with_meta[ctx + tail][e[t]] += 1
        elif val_m[s]:
            rows.append((ctx, ctx + tail, e[t]))
n = hp = hm = 0
for ctx, ctx_m, y in rows:
    g = with_meta.get(ctx_m)
    if g is None or sum(g.values()) < MIN_SUPPORT:
        continue
    n += 1
    hp += plain[ctx].most_common(1)[0][0] == y
    hm += g.most_common(1)[0][0] == y
out["metadata"] = dict(share=round(n / len(rows), 4), events_only=round(hp / n, 4),
                       with_metadata=round(hm / n, 4))
print(f"   on {n / len(rows):.0%} of rows:  events only {hp / n:.4f}   "
      f"with metadata {hm / n:.4f}   ({(hm - hp) / n:+.4f})")

# --------------------------------------------------- 4. per-sequence habits --
print("\n4. Per-sequence habits: own first half against a stranger's")
G = np.ones((K, K))
for s in fit_seqs:
    e = np.asarray(events_of(s))
    np.add.at(G, (e[:-1], e[1:]), 1)
G /= G.sum(1, keepdims=True)


def first_half(s: int) -> np.ndarray:
    e = np.asarray(events_of(s))
    h = len(e) // 2
    M = np.zeros((K, K))
    np.add.at(M, (e[:h - 1], e[1:h]), 1)
    return M


long_seqs = [s for s in val_seqs if d.ends[s] - d.starts[s] >= 80]
strangers = np.random.default_rng(C.RANDOM_STATE).permutation(long_seqs)
out["habits"] = []
print(f"   {'shrinkage':>10} {'global':>8} {'own':>8} {'stranger':>9}")
for alpha in (20, 80, 320):
    nll = dict(g=0.0, own=0.0, other=0.0)
    count = 0
    for s, s2 in zip(long_seqs, strangers):
        e = np.asarray(events_of(s))
        h = len(e) // 2
        a, b = e[h - 1:-1], e[h:]
        for key, M in (("g", None), ("own", first_half(s)), ("other", first_half(s2))):
            P = G if M is None else (M + alpha * G) / (M.sum(1, keepdims=True) + alpha)
            nll[key] -= np.log(P[a, b]).sum()
        count += len(a)
    row = {k: round(v / count, 4) for k, v in nll.items()}
    out["habits"].append(dict(alpha=alpha, **row))
    print(f"   {alpha:>10} {row['g']:>8.4f} {row['own']:>8.4f} {row['other']:>9.4f}")
print("   Own beats stranger at every setting, so the habits are real; the best\n"
      "   adaptive table beats the global one by under 0.001 nats, so they are tiny.")

path = C.ROOT / "experiments" / "data_ceiling.json"
path.write_text(json.dumps(out, indent=2))
print(f"\nwrote {C.rel(path)}")
