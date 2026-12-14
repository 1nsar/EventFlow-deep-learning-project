"""Draw the figures used in the report and the slides.

Nothing is trained here. The data figures are computed from the training file;
every result figure is read from `experiments/` (the results log, the stage
logs, the test result and the saved rollout examples), so the pictures cannot
drift from the tables. Each figure is a single small panel, sized so that its
text stays legible at half the width of a report page or of a slide.

The report and the slides exist in two designs, and the figures are drawn once
for each: `reports/figures/` for the first, `reports/figures_mbzuai/` for the
second, which uses the navy and sand of the university's website.

    PYTHONPATH=. python3 scripts/make_report_figures.py                  # both
    PYTHONPATH=. python3 scripts/make_report_figures.py --design mbzuai  # one
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from sklearn.metrics import mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eventflow import config as C  # noqa: E402
from eventflow import data as D  # noqa: E402

EXP = C.RESULTS_CSV.parent
OUT = C.FIGURE_DIR

HALF = 3.35          # inches: half a report page, and what a slide column scales from
FULL = 6.8
FS = 7.0

# One entry per design. BLUE is the colour of the thing a figure is about,
# ORANGE the contrast (the control, the weaker model), AQUA a third series; the
# three tints are their light fills. Both sets of three were checked for
# separation under colour-vision deficiency and for contrast against white.
DESIGNS = {
    "default": dict(
        out=C.FIGURE_DIR, font=["DejaVu Sans"],
        TEXT="#0b0b0b", MUTED="#52514e", GRID="#e4e3df", NEUTRAL="#8a8984",
        BLUE="#2a78d6", ORANGE="#eb6834", AQUA="#1baf7a",
        TINT="#dbe8f8", TINT_ORANGE="#fde3d6", TINT_AQUA="#d5f1e6",
        DEEP="#0c2f63", PANEL="#f6f6f4", CELL="#f1f1ef"),
    "mbzuai": dict(
        out=C.FIGURE_DIR.parent / "figures_mbzuai", font=["Arial", "DejaVu Sans"],
        TEXT="#0c2945", MUTED="#52525b", GRID="#ebe5d8", NEUTRAL="#8d8779",
        BLUE="#1d5fa8", ORANGE="#b07d1c", AQUA="#1f9a86",
        TINT="#dde8f4", TINT_ORANGE="#f5e6ce", TINT_AQUA="#d6efe9",
        DEEP="#0c2945", PANEL="#faf6ee", CELL="#f4f1ea"),
}
TEXT = MUTED = GRID = NEUTRAL = BLUE = ORANGE = AQUA = ""
TINT = TINT_ORANGE = TINT_AQUA = DEEP = PANEL = CELL = ""


def use_design(name: str) -> None:
    """Point every figure function at one design's colours and output directory."""
    global OUT, TEXT, MUTED, GRID, NEUTRAL, BLUE, ORANGE, AQUA
    global TINT, TINT_ORANGE, TINT_AQUA, DEEP, PANEL, CELL
    d = DESIGNS[name]
    OUT = d["out"]
    TEXT, MUTED, GRID, NEUTRAL = d["TEXT"], d["MUTED"], d["GRID"], d["NEUTRAL"]
    BLUE, ORANGE, AQUA = d["BLUE"], d["ORANGE"], d["AQUA"]
    TINT, TINT_ORANGE, TINT_AQUA = d["TINT"], d["TINT_ORANGE"], d["TINT_AQUA"]
    DEEP, PANEL, CELL = d["DEEP"], d["PANEL"], d["CELL"]
    plt.rcParams.update({
        "font.size": FS, "font.family": d["font"], "pdf.fonttype": 42,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": TEXT,
    })


use_design("default")

NAMES = {
    "COMPONENT_REPLACED": ("comp. replaced", "CMP"), "CONTROL_ALERT": ("control alert", "CTL"),
    "COOLING_ACTIVATED": ("cooling on", "CON"), "COOLING_FAULT": ("cooling fault", "CLF"),
    "EMERGENCY_STOP": ("emergency stop", "EMS"), "LOAD_DECREASE": ("load down", "LD-"),
    "LOAD_INCREASE": ("load up", "LD+"), "MAINTENANCE_CHECK": ("maint. check", "MNT"),
    "PRESSURE_WARNING": ("pressure warn.", "PRS"), "RECOVERY": ("recovery", "REC"),
    "ROUTINE_CHECK": ("routine check", "RTN"), "SENSOR_RESET": ("sensor reset", "SNR"),
    "TEMP_WARNING": ("temp. warn.", "TMP"), "VIBRATION_WARNING": ("vibration warn.", "VIB"),
}


# ----------------------------------------------------------------- helpers --
def results() -> pd.DataFrame:
    df = pd.read_csv(C.RESULTS_CSV)
    return df.sort_values("timestamp").drop_duplicates(["name", "fold", "seed"], keep="last")


def one(df: pd.DataFrame, name: str) -> float | None:
    sub = df[df.name == name]
    return None if sub.empty else float(sub.log_loss.mean())


def canvas(width: float, height: float):
    fig, ax = plt.subplots(figsize=(width, height))
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", labelsize=FS - 0.5, length=0)
    ax.tick_params(axis="y", labelsize=FS, length=0, pad=4)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, name: str, pad: float = 0.02) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight", pad_inches=pad)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


def rows_plot(ax, rows, left, labelfmt="{:.4f}", gap=0.003):
    """Horizontal dot plot: one labelled value per row, best at the bottom."""
    for i, (value, _, colour, bold) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([left, value], [y, y], color=colour, lw=1.4, alpha=0.35, solid_capstyle="round")
        ax.scatter([value], [y], s=26, color=colour, edgecolor="white", linewidth=1.0, zorder=3)
        ax.text(value + gap, y, labelfmt.format(value), va="center", fontsize=FS,
                fontweight="bold" if bold else "normal")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows][::-1])
    for tick, row in zip(ax.get_yticklabels(), rows[::-1]):
        if row[3]:
            tick.set_fontweight("bold")
        if row[2] == NEUTRAL:
            tick.set_color(MUTED)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="x", color=GRID, lw=0.6)


# -------------------------------------------------------------- 1. diagrams --
def box(ax, x, y, w, h, text, fill="white", edge=None, size=FS, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6",
                                facecolor=fill, edgecolor=edge or NEUTRAL, linewidth=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            fontweight=weight, color=TEXT, linespacing=1.25)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6,
                                 color=MUTED, linewidth=0.8, shrinkA=0, shrinkB=0))


def blank(width, height, xmax, ymax):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def pipeline() -> None:
    """From one event history to one probability vector."""
    sel = json.loads((EXP / "selected_config.json").read_text())
    w = sel["final"]["weights"]
    fig, ax = blank(FULL, 1.55, 140, 31)
    box(ax, 0, 8.5, 22, 14, "Event history\nevent · time gap\n· severity", fill=TINT, edge=BLUE)
    members = [
        ("n-gram counts, last 5 events", "ngram"),
        ("Boosted trees, causal features", "gbm"),
        ("GRU × 5 seeds", "gru"),
        ("Transformer, learned pos. × 3 seeds", "transformer"),
        ("Transformer, rotary pos. × 5 seeds", "rotary"),
    ]
    for i, (label, key) in enumerate(members):
        y = 25.2 - i * 6.1
        deep = key in ("gru", "transformer", "rotary")
        box(ax, 27, y, 40, 5, label, fill="white", edge=BLUE if deep else NEUTRAL)
        arrow(ax, 22, 15.5, 27, y + 2.5)
        arrow(ax, 67, y + 2.5, 71, y + 2.5)
        ax.text(113.5, y + 2.5, f"{w.get(key, 0):.2f}", ha="right", va="center", fontsize=FS,
                color=TEXT if w.get(key, 0) > 0 else NEUTRAL,
                fontweight="bold" if w.get(key, 0) > 0.5 else "normal")
        arrow(ax, 103, y + 2.5, 108.5, y + 2.5)
    box(ax, 71, 0.8, 14, 29.4, "Calibrate\neach run\n(one\ntemperature)")
    arrow(ax, 85, 15.5, 89, 15.5)
    box(ax, 89, 0.8, 14, 29.4, "Pool the\nseeds of\neach model\n(geometric\nmean)")
    ax.text(111, 30.7, "blend weight", ha="center", va="top", fontsize=FS - 1, color=MUTED)
    arrow(ax, 114.5, 15.5, 118, 15.5)
    box(ax, 118, 6, 22, 19, "Weighted mean\nof log-probabilities\n→ P(next event),\n14 classes",
        fill=TINT, edge=BLUE)
    save(fig, "pipeline")


def architecture() -> None:
    """The rotary Transformer that carries the submitted blend."""
    cfg = json.loads((EXP / "selected_config.json").read_text())["rotary"]
    fig, ax = blank(FULL, 2.15, 136, 43)
    for i, text in enumerate(["event\nembedding", "gap bucket\n+ log gap", "severity\nembedding"]):
        box(ax, 0, 30 - i * 11.5, 17, 9, text, fill=TINT, edge=BLUE)
        arrow(ax, 17, 34.5 - i * 11.5, 22, 23)
    box(ax, 22, 16, 13, 14, "concatenate\n+ linear\nto d = " f"{cfg['d_model']}")
    arrow(ax, 35, 23, 40, 23)
    ax.add_patch(FancyBboxPatch((40, 5), 58, 36, boxstyle="round,pad=0,rounding_size=0.8",
                                facecolor=PANEL, edgecolor=NEUTRAL, linewidth=0.8,
                                linestyle=(0, (3, 2))))
    ax.text(69, 38.3, f"block, repeated {cfg['n_layers']} times (pre-norm, residual)",
            ha="center", va="center", fontsize=FS, color=MUTED)
    box(ax, 43, 16, 10, 14, "layer\nnorm")
    box(ax, 56, 12, 20, 22, "causal self-attention\n\nqueries and keys\nrotated by position",
        fill=TINT, edge=BLUE, weight="bold")
    box(ax, 79, 16, 16, 14, "layer norm\n+ MLP\n(GELU)")
    arrow(ax, 53, 23, 56, 23)
    arrow(ax, 76, 23, 79, 23)
    arrow(ax, 98, 23, 103, 23)
    box(ax, 103, 16, 10, 14, "layer\nnorm")
    arrow(ax, 113, 23, 118, 30)
    arrow(ax, 113, 23, 118, 14)
    box(ax, 118, 25, 18, 10, "next event\n14-way softmax", fill=TINT, edge=BLUE, weight="bold")
    box(ax, 118, 9, 18, 10, "next gap bucket\n(generator only)")
    ax.text(69, 2.2, "attention score between positions i and j depends on i − j only, "
            "and never on a later position", ha="center", va="center", fontsize=FS, color=MUTED)
    save(fig, "architecture")


def protocol() -> None:
    """Which sequences are used for what, and which positions are scored."""
    fig, ax = blank(FULL, 1.5, 136, 30)
    ax.text(0, 28, "6,500 training sequences, split by sequence", fontsize=FS, va="center",
            fontweight="bold")
    parts = [("fit · 72%\ntrains every model", 72, TINT, BLUE),
             ("inner\n8%", 8, TINT_ORANGE, ORANGE),
             ("val · 20%\nreported only", 20, TINT_AQUA, AQUA)]
    x = 0.0
    for label, share, fill, edge in parts:
        width = share * 1.36
        ax.add_patch(Rectangle((x + 0.3, 15.2), width - 0.6, 10, facecolor=fill, edgecolor=edge,
                               linewidth=0.8))
        ax.text(x + width / 2, 20.2, label, ha="center", va="center", fontsize=FS,
                linespacing=1.3)
        x += width
    ax.text(72 * 1.36 + 5.4, 12.6, "early stopping and calibration, in separate halves",
            ha="right", va="center", fontsize=FS, color=MUTED)
    ax.plot([72 * 1.36 + 5.4, 72 * 1.36 + 5.4], [13.6, 15.2], color=ORANGE, lw=0.7)
    ax.text(0, 9.6, "One sequence of 250 events", fontsize=FS, va="center", fontweight="bold")
    scale = 136 / 250
    ax.add_patch(Rectangle((0.3, 0.8), 90 * scale - 0.6, 6, facecolor=CELL, edgecolor=NEUTRAL,
                           linewidth=0.8))
    ax.add_patch(Rectangle((90 * scale + 0.3, 0.8), 160 * scale - 0.6, 6, facecolor=TINT,
                           edgecolor=BLUE, linewidth=0.8))
    ax.text(45 * scale, 3.8, "positions 0 to 89: in the training loss, not scored",
            ha="center", va="center", fontsize=FS, color=MUTED)
    ax.text(170 * scale, 3.8, "positions 90 and later: scored, as the test set asks",
            ha="center", va="center", fontsize=FS)
    save(fig, "protocol")


# ------------------------------------------------------------------ 2. data --
def data_figures() -> None:
    """Class mix, transition matrix and what each column knows about the next event."""
    data = D.load_train()
    ok = data.target >= 0
    cur, nxt = data.events[ok], data.target[ok]
    n = C.N_CLASSES
    counts = np.zeros((n, n))
    np.add.at(counts, (cur, nxt), 1)
    share = np.bincount(data.events, minlength=n) / len(data.events)
    order = np.argsort(-share)
    labels = [NAMES[C.EVENT_CLASSES[k]][0] for k in order]
    trans = counts / counts.sum(1, keepdims=True)

    # class share, and how often each class repeats itself
    fig, ax = canvas(HALF, 2.35)
    ys = np.arange(n)[::-1]
    ax.barh(ys, share[order] * 100, height=0.62, color=BLUE, zorder=3)
    for y, k in zip(ys, order):
        ax.text(share[k] * 100 + 0.4, y, f"{share[k] * 100:.1f}%", va="center", fontsize=FS - 0.5)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, share.max() * 100 + 4)
    ax.set_ylim(-0.6, n - 0.4)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("Share of all events (%)", fontsize=FS)
    save(fig, "data_classes")

    # transition matrix
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", BLUE, DEEP])
    fig, ax = plt.subplots(figsize=(HALF, 2.75))
    im = ax.imshow(trans[np.ix_(order, order)], cmap=cmap, vmin=0, vmax=0.75, aspect="auto")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=FS - 1.2)
    ax.set_yticklabels(labels, fontsize=FS - 1.2)
    ax.tick_params(length=0, pad=2)
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=0.6)
    ax.tick_params(which="minor", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("Next event", fontsize=FS)
    ax.set_ylabel("Current event", fontsize=FS, color=MUTED)
    bar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=FS - 1, length=0)
    bar.set_label("P(next | current)", fontsize=FS - 0.5, color=MUTED)
    save(fig, "data_transitions")

    # mutual information of each column with the current and the next event
    def mi(column: np.ndarray, y: np.ndarray, discrete: bool = False) -> float:
        x = np.asarray(column, dtype=float)
        keep = np.isfinite(x)
        if discrete:
            codes = x[keep].astype(np.int64)
        else:
            codes = np.asarray(pd.qcut(x[keep], 20, labels=False, duplicates="drop"))
        return float(mutual_info_score(codes, y[keep]))

    frame = data.frame
    rows = []
    for col in C.SENSORS_INFORMATIVE + C.SENSORS_UNINFORMATIVE:
        x = frame[col].to_numpy()[ok]
        rows.append((col.replace("_", " "), mi(x, cur), mi(x, nxt),
                     col in C.SENSORS_UNINFORMATIVE))
    rows.sort(key=lambda r: -r[2])
    decoys = [r for r in rows if r[3]]
    rows = [r for r in rows if not r[3]]
    rows.append((f"{len(decoys)} decoy columns (largest)", max(r[1] for r in decoys),
                 max(r[2] for r in decoys), True))
    fig, ax = canvas(HALF, 2.45)
    for i, (label, m_cur, m_next, _) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([m_next, m_cur], [y, y], color=NEUTRAL, lw=1.2, alpha=0.5, zorder=2)
        ax.scatter([m_cur], [y], s=22, facecolor="white", edgecolor=NEUTRAL, linewidth=1.2,
                   zorder=3, label="with the current event" if i == 0 else None)
        ax.scatter([m_next], [y], s=24, color=BLUE, edgecolor="white", linewidth=0.8, zorder=4,
                   label="with the next event" if i == 0 else None)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(-0.004, 0.118)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("Mutual information of each sensor (nats)", fontsize=FS)
    ax.legend(loc="lower right", frameon=False, fontsize=FS, handletextpad=0.2,
              borderaxespad=0.2)
    save(fig, "data_mi")
    (EXP / "column_information.json").write_text(json.dumps(
        [{"column": r[0], "mi_current_event": round(r[1], 4), "mi_next_event": round(r[2], 4)}
         for r in rows], indent=2))


# --------------------------------------------------------------- 3. results --
def ladder(df: pd.DataFrame) -> None:
    spec = [("class_prior", "Class prior", NEUTRAL), ("template_logreg", "Provided template", NEUTRAL),
            ("ngram_order5", "n-gram, last 5 events", NEUTRAL),
            # Every single-run row is the selected configuration at the same seed.
            ("final_transformer_s2210", "Transformer, learned, one seed", BLUE),
            ("final_gbm", "Boosted trees", BLUE), ("final_gru_s2210", "GRU, one seed", BLUE),
            ("final_pool_gru", "GRU, 5 seeds pooled", BLUE),
            ("final_rotary_s2210", "Transformer, rotary, one seed", BLUE),
            ("final_pool_rotary", "Transformer, rotary, 5 seeds", BLUE),
            ("final_blend", "Submitted blend", BLUE)]
    rows = [(one(df, k), label, c, k == "final_blend") for k, label, c in spec
            if one(df, k) is not None]
    fig, ax = canvas(HALF, 2.35)
    left = min(r[0] for r in rows) - 0.06
    rows_plot(ax, rows, left, "{:.3f}", gap=0.02)
    ax.set_xlim(left, max(r[0] for r in rows) + 0.14)
    ax.set_xlabel("Held-out log loss (lower is better)", fontsize=FS)
    save(fig, "ladder")


def position_encoding(df: pd.DataFrame) -> None:
    spec = [("A6_arch_transformer", "Transformer, learned pos.", NEUTRAL),
            ("A6_arch_transformer_own", "same, our attention (control)", NEUTRAL),
            ("A6_arch_gru", "GRU", NEUTRAL), ("A6_arch_lstm_cpu", "LSTM", NEUTRAL),
            ("A6_arch_tcn", "Dilated causal convolutions", NEUTRAL),
            ("A6_arch_transformer_rope_ctx32", "Transformer, rotary, 32-step window", BLUE),
            ("A6_arch_transformer_rope", "Transformer, rotary positions", BLUE),
            ("A6s_arch_transformer_rope_s7", "same, second seed", BLUE)]
    rows = [(one(df, k), label, c, k == "A6_arch_transformer_rope") for k, label, c in spec
            if one(df, k) is not None]
    fig, ax = canvas(HALF, 2.05)
    left = min(r[0] for r in rows) - 0.012
    rows_plot(ax, rows, left, gap=0.003)
    ax.set_xlim(left, max(r[0] for r in rows) + 0.022)
    ax.set_xlabel("Held-out log loss, same split, seed and budget", fontsize=FS)
    save(fig, "position_encoding")


def training_curves() -> None:
    log = EXP / "logs" / "final.log"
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
    series = [("final_transformer_s2210", "Transformer,\nlearned positions", ORANGE, 0.0),
              ("final_gru_s2210", "GRU", AQUA, 0.014),
              ("final_rotary_s2210", "Transformer,\nrotary positions", BLUE, -0.004)]
    series = [(curves[k], label, c, dy) for k, label, c, dy in series if curves.get(k)]
    if not series:
        return
    fig, ax = canvas(HALF, 2.05)
    last = max(s[0][-1][0] for s in series)
    for pts, label, c, dy in series:
        xs, ys = [p[0] + 1 for p in pts], [p[1] for p in pts]
        ax.plot(xs, ys, color=c, lw=1.5, solid_joinstyle="round", solid_capstyle="round")
        best = min(range(len(ys)), key=ys.__getitem__)
        ax.scatter([xs[best]], [ys[best]], s=24, color=c, edgecolor="white", linewidth=1.0, zorder=3)
        joiner = ", " if "\n" not in label else "\n"
        ax.text(xs[-1] + 1.0, ys[-1] + dy, f"{label}{joiner}best {ys[best]:.3f}", va="center",
                fontsize=FS - 0.5, linespacing=1.2)
    ax.set_xlim(0.5, last + 21)
    ax.set_ylim(1.42, 1.62)
    ax.tick_params(axis="y", colors=MUTED, labelsize=FS - 0.5)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_ylabel("Early-stopping log loss", fontsize=FS)
    ax.set_xlabel("Epoch (dot: the checkpoint that was kept)", fontsize=FS)
    save(fig, "training_curves")


def cv_folds(df: pd.DataFrame) -> None:
    spec = [("cv_ngram", "Smoothed n-gram"), ("cv_transformer", "Transformer, learned pos."),
            ("cv_gbm", "Boosted trees"), ("cv_gru", "GRU"),
            ("cv_rotary", "Transformer, rotary pos."), ("cv_ensemble", "Ensemble of all")]
    rows = [(df[df.name == k].log_loss.tolist(), label) for k, label in spec
            if not df[df.name == k].empty]
    fig, ax = canvas(HALF, 1.85)
    for i, (vals, label) in enumerate(rows):
        y = len(rows) - 1 - i
        mean = sum(vals) / len(vals)
        ax.scatter(vals, [y] * len(vals), s=16, color=BLUE, alpha=0.7, edgecolor="white",
                   linewidth=0.6, zorder=3)
        ax.plot([mean, mean], [y - 0.3, y + 0.3], color=TEXT, lw=1.4, zorder=4)
        ax.text(max(vals) + 0.008, y, f"{mean:.4f}", va="center", fontsize=FS)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows][::-1])
    ax.set_xlim(min(min(v) for v, _ in rows) - 0.012, max(max(v) for v, _ in rows) + 0.055)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("Log loss in each of five folds (bar: the mean)", fontsize=FS)
    save(fig, "cv_folds")


def seed_pooling(df: pd.DataFrame) -> None:
    spec = [("transformer", "Transformer,\nlearned pos."), ("gru", "GRU"),
            ("rotary", "Transformer,\nrotary pos.")]
    data = []
    for tag, label in spec:
        seeds = df[df.name.str.startswith(f"final_{tag}_s")].log_loss.tolist()
        pooled = one(df, f"final_pool_{tag}")
        if seeds and pooled is not None:
            data.append((seeds, pooled, label))
    if not data:
        return
    fig, ax = canvas(HALF, 1.6)
    for i, (seeds, pooled, label) in enumerate(data):
        y = len(data) - 1 - i
        mean = sum(seeds) / len(seeds)
        ax.annotate("", xy=(pooled + 0.0012, y), xytext=(mean - 0.0014, y),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8, mutation_scale=6))
        ax.scatter(seeds, [y] * len(seeds), s=16, facecolor="white", edgecolor=NEUTRAL,
                   linewidth=1.0, zorder=3, label="one seed" if i == 0 else None)
        ax.scatter([pooled], [y], s=30, color=BLUE, edgecolor="white", linewidth=1.0, zorder=4,
                   label="seeds pooled" if i == 0 else None)
        ax.text(pooled - 0.0025, y, f"{pooled:.4f}", va="center", ha="right", fontsize=FS,
                fontweight="bold")
        ax.text(max(seeds) + 0.0025, y, f"{len(seeds)} seeds,\nmean {mean:.4f}", va="center",
                fontsize=FS - 0.5, color=MUTED, linespacing=1.15)
    ax.set_yticks(range(len(data)))
    ax.set_yticklabels([d[2] for d in data][::-1], linespacing=1.15)
    ax.set_xlim(min(d[1] for d in data) - 0.022, max(max(d[0]) for d in data) + 0.034)
    ax.set_ylim(-0.75, len(data) - 0.4)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("Held-out log loss", fontsize=FS)
    ax.legend(loc="lower right", frameon=False, fontsize=FS - 0.5, handletextpad=0.1, ncol=2,
              columnspacing=0.8, borderaxespad=0)
    save(fig, "seed_pooling")


def blend_weights(df: pd.DataFrame) -> None:
    blend = df[df.name == "final_blend"]
    if blend.empty:
        return
    cfg = json.loads(blend.config.iloc[0])
    weights, drop = cfg.get("weights", {}), cfg.get("leave_one_out", {})
    labels = {"rotary": "Transformer, rotary (5 seeds)", "gru": "GRU (5 seeds)",
              "gbm": "Boosted trees", "transformer": "Transformer, learned (3 seeds)",
              "ngram": "Smoothed n-gram"}
    rows = sorted(((weights.get(k, 0.0), drop.get(k), label) for k, label in labels.items()
                   if k in weights), reverse=True)
    fig, ax = canvas(HALF, 1.6)
    for i, (w, cost, label) in enumerate(rows):
        y = len(rows) - 1 - i
        if w > 0:
            ax.barh(y, w, height=0.55, color=BLUE, zorder=3)
        note = f"{w:.2f}" + ("" if cost is None else f"  (without it: {cost:+.4f})")
        ax.text(w + 0.02, y, note, va="center", fontsize=FS - 0.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[2] for r in rows][::-1])
    ax.set_xlim(0, 1.75)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("Blend weight", fontsize=FS, x=0.29)
    save(fig, "blend_weights")


def test_against_heldout(df: pd.DataFrame) -> None:
    path = EXP / "final_test_results.json"
    if not path.exists():
        return
    test = json.loads(path.read_text())
    interval = EXP / "final_test_interval.json"
    ci = json.loads(interval.read_text()) if interval.exists() else None
    spec = [("ngram", "final_ngram", "Smoothed n-gram"),
            ("transformer", "final_pool_transformer", "Transformer, learned pos."),
            ("gbm", "final_gbm", "Boosted trees"), ("gru", "final_pool_gru", "GRU, 5 seeds"),
            ("rotary", "final_pool_rotary", "Transformer, rotary, 5 seeds"),
            ("ensemble", "final_blend", "Submitted blend")]
    rows = [(one(df, held), test[key]["log_loss"], label, key == "ensemble")
            for key, held, label in spec if key in test and one(df, held) is not None]
    fig, ax = canvas(HALF, 2.0)
    for i, (held, scored, label, final) in enumerate(rows):
        y = len(rows) - 1 - i
        if final and ci:
            ax.plot([ci["ci_low"], ci["ci_high"]], [y, y], color=BLUE, lw=4, alpha=0.22,
                    solid_capstyle="round", zorder=1)
        ax.plot([held, scored], [y, y], color=NEUTRAL, lw=1.2, alpha=0.5, zorder=2)
        ax.scatter([held], [y], s=22, facecolor="white", edgecolor=NEUTRAL, linewidth=1.2,
                   zorder=3, label="held-out split" if i == 0 else None)
        ax.scatter([scored], [y], s=26, color=BLUE, edgecolor="white", linewidth=0.8, zorder=4,
                   label="test set" if i == 0 else None)
        ax.text(max(held, scored) + 0.012, y, f"{scored:.3f}", va="center", fontsize=FS,
                fontweight="bold" if final else "normal")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[2] for r in rows][::-1])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(1.33, 1.72)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("Log loss (band: 95% interval of the test score)", fontsize=FS)
    ax.legend(loc="lower right", frameon=False, fontsize=FS - 0.5, handletextpad=0.1,
              borderaxespad=0.1)
    save(fig, "test_against_heldout")


# ------------------------------------------------------------ 4. generation --
def rollouts() -> None:
    """One held-out prefix: its real continuation beside three sampled ones."""
    path = EXP / "generation_examples.json"
    if not path.exists():
        return
    ex = json.loads(path.read_text())[0]
    tail = ex["prefix_tail"]
    rows = [("real continuation", ex["real"])] + [
        (f"sampled rollout {i + 1}", g) for i, g in enumerate(ex["generated"])]
    steps = len(ex["real"])
    fig, ax = blank(FULL, 1.45, len(tail) + steps + 7.6, len(rows) + 1.25)
    x0 = 7.0
    top = len(rows) + 0.1
    ax.text(x0 + len(tail) / 2, top + 0.55, "observed history (last 8 events)", ha="center",
            va="center", fontsize=FS - 0.5, color=MUTED)
    ax.text(x0 + len(tail) + 0.4 + steps / 2, top + 0.55, "the next 20 events", ha="center",
            va="center", fontsize=FS - 0.5, color=MUTED)
    for r, (label, seq) in enumerate(rows):
        y = len(rows) - 1 - r + 0.1
        ax.text(x0 - 0.3, y + 0.42, label, ha="right", va="center", fontsize=FS,
                fontweight="bold" if r == 0 else "normal")
        previous = None
        for j, event in enumerate(tail + seq):
            generated = j >= len(tail)
            x = x0 + j + (0.4 if generated else 0)
            in_run = event == previous
            ax.add_patch(Rectangle((x + 0.04, y + 0.04), 0.92, 0.76,
                                   facecolor=TINT if in_run else (CELL if not generated else "white"),
                                   edgecolor=BLUE if in_run else GRID, linewidth=0.6))
            ax.text(x + 0.5, y + 0.42, NAMES[event][1], ha="center", va="center",
                    fontsize=FS - 1.6, color=TEXT if generated else MUTED)
            previous = event
    save(fig, "rollouts")


def generation_diagnostics() -> None:
    path = EXP / "generation_diagnostics.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    names = {"ancestral (T=1.0)": "Sampling, T = 1", "temperature 0.7": "Temperature 0.7",
             "temperature 1.3": "Temperature 1.3", "top-k = 3": "Top-3 truncation",
             "greedy": "Greedy decoding", "control: shuffled real": "Control: real, shuffled"}
    df = df.sort_values("js_bigram")
    fig, ax = canvas(HALF, 1.85)
    for i, row in enumerate(df.itertuples()):
        y = len(df) - 1 - i
        control = row.decoding.startswith("control")
        colour = ORANGE if control else BLUE
        ax.plot([0.004, row.js_bigram], [y, y], color=colour, lw=1.4, alpha=0.35,
                solid_capstyle="round")
        ax.scatter([row.js_bigram], [y], s=26, color=colour, edgecolor="white", linewidth=1.0,
                   zorder=3)
        ax.text(row.js_bigram * 1.22, y, f"{row.js_bigram:.3f}", va="center", fontsize=FS)
    ax.set_xscale("log")
    ax.set_xlim(0.004, 0.9)
    ax.set_xticks([0.01, 0.1])
    ax.set_xticklabels(["0.01", "0.1"])
    ax.minorticks_off()
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels([names.get(d, d) for d in df.decoding][::-1])
    for tick, d in zip(ax.get_yticklabels(), list(df.decoding)[::-1]):
        if d.startswith("control"):
            tick.set_fontweight("bold")
    ax.set_ylim(-0.6, len(df) - 0.4)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("Bigram divergence from real continuations (log scale)", fontsize=FS)
    save(fig, "generation_diagnostics")


# ------------------------------------------------- 5. the error analysis --
# `eventflow.analysis` fits the model and writes these four pictures as PNGs in
# the first design's colours. The second design redraws them from the numbers
# that run saved, so that nothing has to be fitted again.
def error_figures() -> None:
    path = EXP / "error_by_current_event.csv"
    if path.exists():
        cur = pd.read_csv(path)
        fig, ax = canvas(HALF, 2.25)
        ax.scatter(cur.p_repeat, cur.log_loss, s=20, color=BLUE, edgecolor="white", linewidth=0.8,
                   zorder=3)
        # Five rarely-repeating events sit on top of each other, so they share one label.
        cluster = cur[(cur.p_repeat < 0.08) & (cur.log_loss > 1.9)]
        ax.text(cluster.p_repeat.max() + 0.03, cluster.log_loss.mean(),
                ",\n".join(", ".join(NAMES[e][0] for e in cluster.current_event[i:i + 2])
                           for i in range(0, len(cluster), 2)),
                fontsize=FS - 1.4, color=MUTED, va="center", linespacing=1.2)
        place = {"COOLING_ACTIVATED": (0, -8, "center"), "RECOVERY": (-4, 2, "right"),
                 "COMPONENT_REPLACED": (4, -3, "left")}
        for row in cur.itertuples():
            if row.current_event in set(cluster.current_event):
                continue
            dx, dy, ha = place.get(row.current_event, (4, 1, "left"))
            ax.annotate(NAMES[row.current_event][0], (row.p_repeat, row.log_loss),
                        xytext=(dx, dy), textcoords="offset points", ha=ha,
                        fontsize=FS - 1.4, color=MUTED)
        ax.set_xlim(-0.02, 0.78)
        ax.tick_params(axis="y", colors=MUTED, labelsize=FS - 0.5)
        ax.grid(color=GRID, lw=0.6)
        ax.set_xlabel("P(next event repeats the current one)", fontsize=FS)
        ax.set_ylabel("Log loss, by current event", fontsize=FS)
        save(fig, "error_by_current_event")

    log = EXP / "logs" / "analysis.log"
    found = re.findall(r"^\s+(\d+)[-+]\s*(\d*)\s+n=\s*\d+\s+model\s+([\d.]+)\s+n-gram\s+([\d.]+)",
                       log.read_text(), flags=re.M) if log.exists() else []
    if found:
        labels = [f"{a}–{b}" if b else f"{a}+" for a, b, _, _ in found]
        xs = range(len(found))
        fig, ax = canvas(HALF, 2.25)
        for column, colour, label in ((3, ORANGE, "n-gram, last 5 events"),
                                      (2, BLUE, "Transformer, rotary positions")):
            ys = [float(f[column]) for f in found]
            ax.plot(xs, ys, color=colour, lw=1.5, marker="o", ms=3.2, mec="white", mew=0.6)
            ax.text(0, ys[0] - 0.014, label, fontsize=FS, va="top", ha="left")
        ax.set_xticks(list(xs))
        ax.set_xticklabels(labels, fontsize=FS - 1)
        ax.set_ylim(1.36, 1.70)
        ax.tick_params(axis="y", colors=MUTED, labelsize=FS - 0.5)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_xlabel("Length of the observed history (events)", fontsize=FS)
        ax.set_ylabel("Log loss", fontsize=FS)
        save(fig, "error_vs_prefix")

    path = EXP / "confusion_matrix.csv"
    if path.exists():
        cm = np.loadtxt(path, delimiter=",")
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        n = len(cm)
        labels = [NAMES[c][0] for c in C.EVENT_CLASSES]
        cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", BLUE, DEEP])
        fig, ax = plt.subplots(figsize=(HALF, 2.75))
        im = ax.imshow(cm, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=90, fontsize=FS - 1.2)
        ax.set_yticklabels(labels, fontsize=FS - 1.2)
        ax.tick_params(length=0, pad=2)
        ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
        ax.grid(which="minor", color=GRID, lw=0.6)
        ax.tick_params(which="minor", length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xlabel("Predicted (top-1)", fontsize=FS)
        ax.set_ylabel("True next event", fontsize=FS, color=MUTED)
        bar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=FS - 1, length=0)
        bar.set_label("Share of the row", fontsize=FS - 0.5, color=MUTED)
        save(fig, "confusion")

    # The reliability curve was not saved as numbers. Its picture is three inks
    # on white (two series and black), so every pixel is a mixture of the four,
    # and the mixture can be solved for and repainted in this design's colours.
    source = C.FIGURE_DIR / "reliability.png"
    if source.exists():
        from matplotlib.colors import to_rgb
        image = plt.imread(source)[..., :3].astype(float)
        white = np.ones(3)
        old = np.array([to_rgb("#1f77b4"), to_rgb("#ff7f0e"), to_rgb("#000000")]) - white
        new = np.array([to_rgb(BLUE), to_rgb(ORANGE), to_rgb(TEXT)]) - white
        mix = np.clip((image - white) @ np.linalg.inv(old), 0, 1)
        OUT.mkdir(parents=True, exist_ok=True)
        plt.imsave(OUT / "reliability.png", np.clip(white + mix @ new, 0, 1))
        print(f"wrote {(OUT / 'reliability.png').relative_to(ROOT)}")


def draw_all(design: str) -> None:
    use_design(design)
    frame = results()
    pipeline()
    architecture()
    protocol()
    ladder(frame)
    position_encoding(frame)
    training_curves()
    cv_folds(frame)
    seed_pooling(frame)
    blend_weights(frame)
    test_against_heldout(frame)
    rollouts()
    generation_diagnostics()
    data_figures()
    if design != "default":
        error_figures()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--design", choices=[*DESIGNS, "all"], default="all")
    args = ap.parse_args()
    for chosen in (DESIGNS if args.design == "all" else [args.design]):
        draw_all(chosen)
