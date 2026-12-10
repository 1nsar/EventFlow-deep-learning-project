"""Draw the figures in docs/RESULTS.md from the experiment log.

Nothing is trained here. Every value is read from `experiments/results.csv`,
`experiments/selected_config.json` or the stage log `experiments/logs/final.log`,
so the pictures cannot drift from the report. Each figure is written twice,
for light and for dark pages.

    PYTHONPATH=. python3 scripts/make_result_figures.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eventflow import config as C  # noqa: E402

OUT = ROOT / "docs" / "img"
LOGS = C.RESULTS_CSV.parent / "logs"

THEMES = {
    "light": dict(surface="#fcfcfb", text="#0b0b0b", muted="#52514e", grid="#e4e3df",
                  neutral="#8a8984", blue="#2a78d6", orange="#eb6834", aqua="#1baf7a"),
    "dark": dict(surface="#1a1a19", text="#f0efec", muted="#c3c2b7", grid="#3a3a38",
                 neutral="#8f8e88", blue="#3987e5", orange="#d95926", aqua="#199e70"),
}


def results() -> pd.DataFrame:
    df = pd.read_csv(C.RESULTS_CSV)
    return df.sort_values("timestamp").drop_duplicates(["name", "fold", "seed"], keep="last")


def one(df: pd.DataFrame, name: str) -> float | None:
    sub = df[df.name == name]
    return None if sub.empty else float(sub.log_loss.mean())


def canvas(t: dict, width: float, height: float):
    fig, ax = plt.subplots(figsize=(width, height), dpi=200)
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", colors=t["muted"], labelsize=8.5, length=0)
    ax.tick_params(axis="y", colors=t["text"], labelsize=9.5, length=0, pad=8)
    ax.set_axisbelow(True)
    return fig, ax


def finish(fig, ax, t: dict, title: str, xlabel: str, name: str, theme: str) -> None:
    # The title sits at the figure's left edge, not the plot's, so long row
    # labels cannot push it off the page.
    fig.text(0.012, 0.975, title, fontsize=11.5, color=t["text"], fontweight="bold",
             ha="left", va="top")
    ax.set_xlabel(xlabel, fontsize=9.5, color=t["muted"], labelpad=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}_{theme}.png"
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


# ---------------------------------------------------------- 1. positions ----
def position_encoding(df: pd.DataFrame, theme: str) -> None:
    """The architecture rows at one size, seed and budget: one change at a time."""
    t = THEMES[theme]
    rows = [
        ("A6_arch_transformer", "Transformer, learned positions", "neutral"),
        ("A6_arch_transformer_own", "same, hand-written attention (control)", "neutral"),
        ("A6_arch_gru", "GRU", "neutral"),
        ("A6_arch_lstm_cpu", "LSTM", "neutral"),
        ("A6_arch_tcn", "Dilated causal convolutions", "neutral"),
        ("A6_arch_transformer_rope_ctx32", "Transformer, rotary, 32-step window", "blue"),
        ("A6_arch_transformer_rope", "Transformer, rotary positions", "blue"),
        ("A6s_arch_transformer_rope_s7", "same, second seed", "blue"),
    ]
    rows = [(one(df, k), label, c) for k, label, c in rows if one(df, k) is not None]
    fig, ax = canvas(t, 8.6, 3.7)
    left = min(v for v, _, _ in rows) - 0.012
    for i, (v, label, c) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([left, v], [y, y], color=t[c], lw=2, alpha=0.35, solid_capstyle="round")
        ax.scatter([v], [y], s=70, color=t[c], edgecolor=t["surface"], linewidth=2, zorder=3)
        ax.text(v + 0.0025, y, f"{v:.4f}", va="center", fontsize=9.5, color=t["text"])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows][::-1])
    ax.set_xlim(left, max(v for v, _, _ in rows) + 0.014)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.grid(axis="x", color=t["grid"], lw=0.8)
    finish(fig, ax, t, "Only the position encoding changed: the Transformer goes from last to first",
           "Validation log loss, same split and training budget (lower is better)",
           "position_encoding", theme)


# ------------------------------------------------------------- 2. curves ----
def training_curves(theme: str) -> None:
    """Early-stopping loss per epoch for the three deep members of the blend."""
    t = THEMES[theme]
    log = LOGS / "final.log"
    if not log.exists():
        return
    curves, buffer = {}, []
    for line in log.read_text().splitlines():
        m = re.match(r"\s+epoch\s+(\d+)\s+train\s+([\d.]+)\s+inner\s+([\d.]+)", line)
        if m:
            buffer.append((int(m.group(1)), float(m.group(3))))
            continue
        m = re.match(r"\s+(final_\S+)\s+log loss", line)
        if m:
            curves[m.group(1)], buffer = buffer, []
    series = [("final_transformer_s2210", "Transformer, learned positions", "orange"),
              ("final_gru_s2210", "GRU", "aqua"),
              ("final_rotary_s2210", "Transformer, rotary positions", "blue")]
    series = [(curves[k], label, c) for k, label, c in series if curves.get(k)]
    if not series:
        return
    fig, ax = canvas(t, 8.6, 4.0)
    last = max(pts[-1][0] for pts, _, _ in series)
    for pts, label, c in series:
        xs, ys = [p[0] + 1 for p in pts], [p[1] for p in pts]
        ax.plot(xs, ys, color=t[c], lw=2, solid_joinstyle="round", solid_capstyle="round")
        best = min(range(len(ys)), key=ys.__getitem__)
        ax.scatter([xs[best]], [ys[best]], s=70, color=t[c], edgecolor=t["surface"],
                   linewidth=2, zorder=3)
        ax.text(xs[-1] + 0.6, ys[-1], f"{label}\nbest {ys[best]:.3f}", va="center",
                fontsize=9, color=t["text"], linespacing=1.3)
    ax.set_xlim(0.5, last + 13)
    ax.set_ylim(1.42, 1.62)
    ax.tick_params(axis="y", colors=t["muted"], labelsize=8.5)
    ax.grid(axis="y", color=t["grid"], lw=0.8)
    ax.set_ylabel("Log loss on the early-stopping split", fontsize=9.5, color=t["muted"],
                  labelpad=8)
    finish(fig, ax, t, "The rotary Transformer keeps improving after the other two have stopped",
           "Epoch (the dot marks the checkpoint that was kept)", "training_curves", theme)


# ---------------------------------------------------------------- 3. cv ----
def cv_folds(df: pd.DataFrame, theme: str) -> None:
    """Five folds per model: the spread across folds against the gap between models."""
    t = THEMES[theme]
    rows = [("cv_ngram", "Smoothed n-gram"), ("cv_transformer", "Transformer, learned positions"),
            ("cv_gbm", "Gradient-boosted trees"), ("cv_gru", "GRU"),
            ("cv_rotary", "Transformer, rotary positions"), ("cv_ensemble", "Ensemble of all members")]
    rows = [(df[df.name == k].log_loss.tolist(), label) for k, label in rows
            if not df[df.name == k].empty]
    fig, ax = canvas(t, 8.6, 3.3)
    for i, (vals, label) in enumerate(rows):
        y = len(rows) - 1 - i
        mean = sum(vals) / len(vals)
        ax.scatter(vals, [y] * len(vals), s=46, color=t["blue"], alpha=0.75,
                   edgecolor=t["surface"], linewidth=1.2, zorder=3)
        ax.plot([mean, mean], [y - 0.3, y + 0.3], color=t["text"], lw=2, zorder=4,
                solid_capstyle="round")
        ax.text(max(vals) + 0.006, y, f"{mean:.4f}", va="center", fontsize=9.5, color=t["text"])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows][::-1])
    ax.set_xlim(min(min(v) for v, _ in rows) - 0.012, max(max(v) for v, _ in rows) + 0.03)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.grid(axis="x", color=t["grid"], lw=0.8)
    finish(fig, ax, t, "The ranking holds in every fold",
           "Log loss in each of five folds (dots) and their mean (bar and number)",
           "cv_folds", theme)


# ------------------------------------------------------------ 4. pooling ----
def seed_pooling(df: pd.DataFrame, theme: str) -> None:
    """Individual training seeds against their pooled prediction."""
    t = THEMES[theme]
    rows = [("transformer", "Transformer, learned positions"), ("gru", "GRU"),
            ("rotary", "Transformer, rotary positions")]
    data = []
    for tag, label in rows:
        seeds = df[df.name.str.startswith(f"final_{tag}_s")].log_loss.tolist()
        pooled = one(df, f"final_pool_{tag}")
        if seeds and pooled is not None:
            data.append((seeds, pooled, label))
    if not data:
        return
    fig, ax = canvas(t, 8.6, 2.6)
    for i, (seeds, pooled, label) in enumerate(data):
        y = len(data) - 1 - i
        mean = sum(seeds) / len(seeds)
        ax.annotate("", xy=(pooled + 0.0012, y), xytext=(mean - 0.0012, y),
                    arrowprops=dict(arrowstyle="-|>", color=t["muted"], lw=1.2))
        ax.scatter(seeds, [y] * len(seeds), s=46, facecolor=t["surface"], edgecolor=t["neutral"],
                   linewidth=1.6, zorder=3, label="one seed" if i == 0 else None)
        ax.scatter([pooled], [y], s=90, color=t["blue"], edgecolor=t["surface"], linewidth=2,
                   zorder=4, label="seeds pooled" if i == 0 else None)
        ax.text(pooled - 0.002, y, f"{pooled:.4f}", va="center", ha="right", fontsize=9.5,
                color=t["text"])
        ax.text(max(seeds) + 0.002, y, f"{len(seeds)} seeds, mean {mean:.4f}", va="center",
                fontsize=9, color=t["muted"])
    ax.set_yticks(range(len(data)))
    ax.set_yticklabels([d[2] for d in data][::-1])
    lo = min(d[1] for d in data)
    hi = max(max(d[0]) for d in data)
    ax.set_xlim(lo - 0.014, hi + 0.03)
    ax.set_ylim(-0.7, len(data) - 0.3)
    ax.grid(axis="x", color=t["grid"], lw=0.8)
    legend = ax.legend(loc="lower right", frameon=False, fontsize=9, handletextpad=0.3)
    for text in legend.get_texts():
        text.set_color(t["text"])
    finish(fig, ax, t, "Pooling seeds is worth far more than the spread between them",
           "Validation log loss (lower is better)", "seed_pooling", theme)


# ------------------------------------------------------------- 5. blend ----
def blend_weights(df: pd.DataFrame, theme: str) -> None:
    """Fitted weight of each member, and what the blend loses without it."""
    t = THEMES[theme]
    blend = df[df.name == "final_blend"]
    if blend.empty:
        return
    cfg = json.loads(blend.config.iloc[0])
    weights, drop = cfg.get("weights", {}), cfg.get("leave_one_out", {})
    labels = {"rotary": "Transformer, rotary positions (5 seeds pooled)",
              "gru": "GRU (5 seeds pooled)", "gbm": "Gradient-boosted trees",
              "transformer": "Transformer, learned positions (3 seeds pooled)",
              "ngram": "Smoothed n-gram"}
    rows = sorted(((weights.get(k, 0.0), drop.get(k), label) for k, label in labels.items()
                   if k in weights), reverse=True)
    fig, ax = canvas(t, 8.6, 2.9)
    for i, (w, cost, label) in enumerate(rows):
        y = len(rows) - 1 - i
        if w > 0:
            ax.barh(y, w, height=0.5, color=t["blue"], zorder=3)
        note = f"{w:.3f}" + ("" if cost is None else f"   removing it costs {cost:+.4f}")
        ax.text(w + 0.012, y, note, va="center", fontsize=9.5, color=t["text"])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[2] for r in rows][::-1])
    ax.set_xlim(0, 1.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.grid(axis="x", color=t["grid"], lw=0.8)
    finish(fig, ax, t, f"The submitted blend ({float(blend.log_loss.iloc[0]):.4f}) is carried by one member",
           "Blend weight", "blend_weights", theme)


if __name__ == "__main__":
    frame = results()
    for name in THEMES:
        position_encoding(frame, name)
        training_curves(name)
        cv_folds(frame, name)
        seed_pooling(frame, name)
        blend_weights(frame, name)
