"""Draw the model-comparison figure shown at the top of the README.

Every value is read from `experiments/results.csv`, so the picture cannot drift
from the report. Two versions are written, one for light and one for dark
pages; the README picks between them with the reader's colour scheme.

    PYTHONPATH=. python3 scripts/make_readme_figure.py
"""
from __future__ import annotations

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

# (row in the results log, label, kind)
ROWS = [
    ("class_prior", "Class prior", "reference"),
    ("template_logreg", "Provided template (current row only)", "reference"),
    ("ngram_order5", "Smoothed n-gram, last 5 events", "reference"),
    ("transformer", "Transformer, learned positions", "model"),
    ("final_gbm", "Gradient-boosted trees", "model"),
    ("final_gru_s2210", "GRU, one seed", "model"),
    ("final_pool_gru", "GRU, 5 seeds pooled", "model"),
    ("final_rotary_s2210", "Transformer, rotary positions, one seed", "model"),
    ("final_pool_rotary", "Transformer, rotary positions, 5 seeds pooled", "model"),
    ("final_blend", "Submitted blend", "final"),
]

THEMES = {
    "light": dict(surface="#fcfcfb", text="#0b0b0b", muted="#52514e", grid="#e4e3df",
                  reference="#8a8984", model="#2a78d6"),
    "dark": dict(surface="#1a1a19", text="#f0efec", muted="#c3c2b7", grid="#3a3a38",
                 reference="#8f8e88", model="#3987e5"),
}


def load() -> list[tuple[str, str, float]]:
    df = pd.read_csv(C.RESULTS_CSV)
    df = df.sort_values("timestamp").drop_duplicates(["name", "fold", "seed"], keep="last")
    rows = []
    for key, label, kind in ROWS:
        sub = df[df.name == key]
        if not sub.empty:
            rows.append((label, kind, float(sub.log_loss.mean())))
    return rows


def draw(rows, theme: str) -> None:
    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(8.6, 4.3), dpi=200)
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])

    lo = min(v for _, _, v in rows)
    hi = max(v for _, _, v in rows)
    left = lo - 0.06
    for i, (label, kind, value) in enumerate(rows):
        y = len(rows) - 1 - i
        colour = t["reference"] if kind == "reference" else t["model"]
        ax.plot([left, value], [y, y], color=colour, lw=2, alpha=0.35,
                solid_capstyle="round", zorder=2)
        ax.scatter([value], [y], s=150 if kind == "final" else 70, color=colour,
                   edgecolor=t["surface"], linewidth=2, zorder=3)
        # the tiny offset makes 2.1655 print as 2.166, as the report's tables do
        ax.text(value + (0.02 if kind == "final" else 0.012), y,
                f"{value + 1e-9:.3f}", va="center", ha="left",
                fontsize=9.5, color=t["text"],
                fontweight="bold" if kind == "final" else "normal")

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=9.5)
    for tick, (_, kind, _) in zip(ax.get_yticklabels(), rows[::-1]):
        tick.set_color(t["text"] if kind != "reference" else t["muted"])
        if kind == "final":
            tick.set_fontweight("bold")
    ax.set_xlim(left, hi + 0.09)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("Validation log loss (lower is better)", fontsize=9.5,
                  color=t["muted"], labelpad=8)
    ax.tick_params(axis="x", colors=t["muted"], labelsize=8.5, length=0)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.grid(axis="x", color=t["grid"], lw=0.8, zorder=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title("From the class prior to the submitted blend",
                 fontsize=11.5, color=t["text"], loc="left", pad=12, fontweight="bold")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"model_comparison_{theme}.png"
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    data = load()
    for name in THEMES:
        draw(data, name)
