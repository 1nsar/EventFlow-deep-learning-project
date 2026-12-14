"""Error analysis of the final model, and the figures used in the report.

Produces, for the best single model:

  * log loss per true next-event class, and where the total loss is concentrated
  * log loss as a function of prefix length
  * log loss as a function of the current event (bursts vs transitions)
  * a top-1 confusion matrix
  * a reliability curve before and after temperature scaling
  * a head-to-head comparison against the count-based reference, to show what
    the sequence model actually buys

Run with:  PYTHONPATH=. python3 -m eventflow.analysis
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from .evaluate import (
    apply_temperature,
    bootstrap_ci,
    confusion,
    fit_temperature,
    log_loss,
    log_loss_by_group,
    per_class_log_loss,
    reliability_curve,
)
from .models import NeuralConfig, NeuralModel, NGramModel

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 160, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.25, "figure.facecolor": "white",
})


def main() -> None:
    C.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    dataset = D.load_train()
    fit, inner, val = D.holdout_split(dataset.n_seq)
    val_rows = np.flatnonzero(dataset.eval_mask(val))
    inner_rows = np.flatnonzero(dataset.eval_mask(inner))
    y = dataset.target[val_rows]

    # The analysis must describe the model that was actually selected, so the
    # architecture and the smoothing come from the frozen configuration rather
    # than from constants that could drift away from it.
    sel = json.loads((C.RESULTS_CSV.parent / "selected_config.json").read_text())
    # The member that carries most of the blend's weight: the rotary Transformer
    # once it has been selected, the recurrent network before that.
    key = "rotary" if "rotary" in sel else "gru"
    print(f"fitting the models used for the analysis: {key} {sel[key]}, "
          f"n-gram order {sel['ngram_order']} alpha {sel['ngram_alpha']}")
    # Unlike `run_experiment`, which stops on one half of `inner` and calibrates
    # on the other, this single model uses the whole of `inner` for both. The
    # two agree to the fifth decimal (1.43443 here, 1.43444 for the same
    # configuration and seed in results.csv), so the analysis describes the
    # logged model.
    model = NeuralModel(NeuralConfig(**sel[key])).fit(dataset, fit, inner, verbose=False)
    ngram = NGramModel(sel["ngram_order"], sel["ngram_alpha"]).fit(
        dataset, dataset.train_mask(fit))

    p_raw = model.predict_proba(dataset, val_rows)
    temp = fit_temperature(model.predict_proba(dataset, inner_rows), dataset.target[inner_rows])
    p = apply_temperature(p_raw, temp)
    p_ngram = ngram.predict_proba(dataset, val_rows)

    lo, hi = bootstrap_ci(p, y, dataset.seq_index[val_rows], n_boot=200)
    summary = {
        "model": key,
        "temperature": round(temp, 4),
        "log_loss": round(log_loss(p, y), 5),
        "log_loss_uncalibrated": round(log_loss(p_raw, y), 5),
        "log_loss_ci95": [round(lo, 5), round(hi, 5)],
        "ngram_log_loss": round(log_loss(p_ngram, y), 5),
        "n_eval": int(len(y)),
    }
    print(json.dumps(summary, indent=2))

    # ---------------------------------------------------- per-class losses --
    per_class = per_class_log_loss(p, y)
    share = {
        name: float(
            -np.log(np.clip(p[y == k, k], 1e-15, None)).sum() / -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, None)).sum()
        )
        for k, name in enumerate(C.EVENT_CLASSES)
    }
    freq = np.bincount(y, minlength=C.N_CLASSES) / len(y)
    per_class_df = pd.DataFrame({
        "class": C.EVENT_CLASSES,
        "frequency": freq.round(4),
        "log_loss": [round(per_class[c], 4) for c in C.EVENT_CLASSES],
        "share_of_total_loss": [round(share[c], 4) for c in C.EVENT_CLASSES],
    }).sort_values("share_of_total_loss", ascending=False)
    print("\nper-class error:\n", per_class_df.to_string(index=False))
    per_class_df.to_csv(C.RESULTS_CSV.parent / "error_per_class.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    order = per_class_df["class"].tolist()
    ax[0].barh(order[::-1], per_class_df["log_loss"][::-1], color="#4C72B0")
    ax[0].set_xlabel("log loss")
    ax[0].set_title("Error by true next event")
    ax[1].barh(order[::-1], per_class_df["share_of_total_loss"][::-1], color="#C44E52")
    ax[1].set_xlabel("share of total loss")
    ax[1].set_title("Where the loss is concentrated")
    fig.tight_layout()
    fig.savefig(C.FIGURE_DIR / "error_per_class.png")
    plt.close(fig)

    # ------------------------------------------------- loss vs prefix size --
    prefix = dataset.pos[val_rows] + 1
    bucket = np.clip((prefix - 90) // 20, 0, 7)
    by_prefix = log_loss_by_group(p, y, bucket)
    by_prefix_ngram = log_loss_by_group(p_ngram, y, bucket)
    xs = sorted(by_prefix)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(xs, [by_prefix[b]["log_loss"] for b in xs], "o-", label="rotary Transformer" if key == "rotary" else "recurrent model")
    ax.plot(xs, [by_prefix_ngram[b]["log_loss"] for b in xs], "s--", label=f"order-{sel['ngram_order']} n-gram")
    labels = [f"{90+20*b}-{109+20*b}" for b in xs]
    labels[-1] = f"{90+20*xs[-1]}+"      # the last bucket is clipped, so it is open-ended
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_xlabel("prefix length")
    ax.set_ylabel("log loss")
    ax.legend()
    ax.set_title("Does more history help?")
    fig.tight_layout()
    fig.savefig(C.FIGURE_DIR / "error_vs_prefix.png")
    plt.close(fig)
    print("\nlog loss by prefix length:")
    for b in xs:
        tag = f"{90+20*b:3d}+   " if b == xs[-1] else f"{90+20*b:3d}-{109+20*b:3d}"
        print(f"  {tag}  n={by_prefix[b]['n']:6d}  "
              f"model {by_prefix[b]['log_loss']:.4f}   n-gram {by_prefix_ngram[b]['log_loss']:.4f}")

    # --------------------------------------------- loss vs current event ----
    cur = dataset.events[val_rows]
    by_cur = log_loss_by_group(p, y, cur)
    rows = [{"current_event": C.EVENT_CLASSES[k], "n": by_cur[k]["n"],
             "log_loss": round(by_cur[k]["log_loss"], 4),
             "p_repeat": round(float((y[cur == k] == k).mean()), 4)}
            for k in sorted(by_cur)]
    cur_df = pd.DataFrame(rows).sort_values("log_loss")
    print("\nlog loss by current event:\n", cur_df.to_string(index=False))
    cur_df.to_csv(C.RESULTS_CSV.parent / "error_by_current_event.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.scatter(cur_df["p_repeat"], cur_df["log_loss"], s=28, color="#4C72B0")
    for _, r in cur_df.iterrows():
        ax.annotate(r["current_event"][:14], (r["p_repeat"], r["log_loss"]),
                    fontsize=6, xytext=(3, 2), textcoords="offset points")
    ax.set_xlabel("P(next event repeats the current one)")
    ax.set_ylabel("log loss")
    ax.set_title("Sticky states are easy, transitions are not")
    fig.tight_layout()
    fig.savefig(C.FIGURE_DIR / "error_by_current_event.png")
    plt.close(fig)

    # ------------------------------------------------------- confusion -----
    cm = confusion(p, y)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(C.N_CLASSES))
    ax.set_yticks(range(C.N_CLASSES))
    short = [c[:16] for c in C.EVENT_CLASSES]
    ax.set_xticklabels(short, rotation=90, fontsize=6)
    ax.set_yticklabels(short, fontsize=6)
    ax.set_xlabel("predicted (top-1)")
    ax.set_ylabel("true next event")
    ax.set_title("Top-1 confusion, row-normalised")
    ax.grid(False)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(C.FIGURE_DIR / "confusion.png")
    plt.close(fig)
    np.savetxt(C.RESULTS_CSV.parent / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")

    never = [C.EVENT_CLASSES[k] for k in range(C.N_CLASSES) if cm[:, k].sum() == 0]
    print(f"\nclasses never predicted as top-1: {never or 'none'}")

    # ------------------------------------------------------ calibration ----
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    for probs, label in [(p_raw, "uncalibrated"), (p, f"temperature {temp:.3f}")]:
        xs_, ys_, _ = reliability_curve(probs, y)
        ax.plot(xs_, ys_, "o-", label=label, ms=4)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    ax.legend()
    ax.set_title("Reliability")
    fig.tight_layout()
    fig.savefig(C.FIGURE_DIR / "reliability.png")
    plt.close(fig)

    # ------------------------------------------- head-to-head vs n-gram ----
    d_model = -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, None))
    d_ngram = -np.log(np.clip(p_ngram[np.arange(len(y)), y], 1e-15, None))
    delta = d_ngram - d_model
    wins = pd.DataFrame({"current": [C.EVENT_CLASSES[k] for k in cur],
                         "gain": delta}).groupby("current")["gain"].agg(["mean", "size"])
    wins = wins.sort_values("mean", ascending=False).round(4)
    print("\nadvantage of the sequence model over the n-gram, by current event:")
    print(wins.to_string())
    wins.to_csv(C.RESULTS_CSV.parent / "model_vs_ngram.csv")

    (C.RESULTS_CSV.parent / "error_analysis_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nfigures written to {C.rel(C.FIGURE_DIR)}")


if __name__ == "__main__":
    main()
