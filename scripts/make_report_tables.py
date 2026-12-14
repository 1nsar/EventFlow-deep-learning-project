"""Generate the report's LaTeX tables directly from experiments/results.csv.

Nothing in the report is typed by hand: every table in this file is built from
the experiment log, so regenerating the experiments regenerates the report, and
a number in the write-up can always be traced back to a logged run.

    PYTHONPATH=. python3 scripts/make_report_tables.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eventflow import config as C  # noqa: E402

OUT = ROOT / "reports" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

EOL = r" \\"


def load() -> pd.DataFrame:
    if not C.RESULTS_CSV.exists():
        raise SystemExit(f"{C.rel(C.RESULTS_CSV)} not found -- run the experiment stages first")
    df = pd.read_csv(C.RESULTS_CSV)
    # Keep the most recent run of each (name, fold, seed): re-running a stage
    # must replace its rows rather than silently average old and new code.
    return df.sort_values("timestamp").drop_duplicates(["name", "fold", "seed"], keep="last")


def fmt(x, nd=4):
    return "--" if x is None or pd.isna(x) else f"{x:.{nd}f}"


def write(name: str, body: str) -> None:
    (OUT / name).write_text(body + "\n")
    print(f"wrote {C.rel(OUT / name)}")


def selected() -> dict:
    path = C.RESULTS_CSV.parent / "selected_config.json"
    return json.loads(path.read_text()) if path.exists() else {}


def one(df: pd.DataFrame, name: str, col: str = "log_loss"):
    sub = df[df.name == name]
    return None if sub.empty else float(sub[col].mean())


# ------------------------------------------------------------- baselines ---
def table_baselines(df: pd.DataFrame) -> None:
    """The reference ladder, sorted by score rather than by family.

    Sorting by log loss is the point of the table: it puts the provided
    template between the order-1 and order-2 count models, which is the single
    most informative fact about it.
    """
    sel = selected()
    rows = []
    for key, label, info in [("uniform", "Uniform", "none"),
                             ("class_prior", "Class prior", "class frequencies")]:
        v = one(df, key)
        if v is not None:
            rows.append((v, label, info))
    for order in range(1, 6):
        sub = df[df.name == f"ngram_order{order}"]
        if sub.empty:
            continue
        alpha = json.loads(sub.config.iloc[0]).get("alpha", "")
        star = r"$^{\star}$" if order == sel.get("ngram_order") else ""
        plural = "s" if order > 1 else ""
        rows.append((float(sub.log_loss.iloc[0]), f"$n$-gram, order {order}{star}",
                     f"last {order} event{plural}, $\\alpha = {alpha}$"))
    v = one(df, "template_logreg")
    if v is not None:
        rows.append((v, r"Provided template$^{\ddagger}$", "current row only"))

    lines = [r"\begin{tabular}{llr}", r"\toprule",
             r"Reference & Information used & Log loss" + EOL, r"\midrule"]
    for v, label, info in sorted(rows, key=lambda r: -r[0]):
        lines.append(f"{label} & {info} & {fmt(v)}" + EOL)
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("table_baselines.tex", "\n".join(lines))


# ------------------------------------------------------- main comparison ---
def selected_run(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """The sweep run that `--stage select` chose: the best of its family."""
    sub = df[df.name.str.startswith(prefix)]
    return sub.loc[[sub.log_loss.idxmin()]] if not sub.empty else sub


def table_main(df: pd.DataFrame) -> None:
    """Every approach on the held-out split and under five-fold CV.

    Both columns describe the same thing: the configuration the sweeps
    selected, which is the one cross-validation refits in every fold. The
    held-out column is that configuration's run on the reported split. (The
    controlled experiments use the configuration from before tuning, at one
    size and seed, so their reference rows carry different numbers; mixing the
    two in one table would make cross-validation look better than the held-out
    score when it is in fact slightly worse.)
    """
    order = selected().get("ngram_order", 4)
    approaches = [
        (f"Smoothed $n$-gram (order {order})", f"ngram_order{order}", "cv_ngram"),
        ("Gradient-boosted trees", "tune_gbm", "cv_gbm"),
        ("Transformer, learned positions", "tune_trf", "cv_transformer"),
        ("Recurrent network (GRU)", "tune_gru", "cv_gru"),
        ("Transformer, rotary positions", "tune_rotary", "cv_rotary"),
        ("Ensemble of all members", None, "cv_ensemble"),
    ]
    rows = []
    for label, hold_key, cv_key in approaches:
        hold = selected_run(df, hold_key) if hold_key else df.iloc[0:0]
        cv = df[df.name == cv_key]
        if hold.empty and cv.empty:
            continue
        # Accuracy is reported from the cross-validation folds for every row, so
        # the column means the same thing throughout: the ensemble has no
        # single-seed held-out run, and silently substituting one source for
        # another would make the column incomparable down its own length.
        acc = cv.accuracy.mean() if not cv.empty else None
        rows.append((label,
                     float(hold.log_loss.mean()) if not hold.empty else None,
                     float(acc) if acc is not None else None,
                     float(cv.log_loss.mean()) if not cv.empty else None,
                     float(cv.log_loss.std()) if len(cv) > 1 else None,
                     len(cv)))

    def sort_key(r):
        return -(r[3] if r[3] is not None else (r[1] or 0))

    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Model & Held-out & CV mean & $\pm$ & CV acc." + EOL,
             r"\midrule"]
    for label, hold, acc, cvm, cvs, nf in sorted(rows, key=sort_key):
        lines.append(f"{label} & {fmt(hold)} & {fmt(cvm)} & {fmt(cvs)} & "
                     f"{fmt(acc, 3)}" + EOL)
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("table_main.tex", "\n".join(lines))


# -------------------------------------------------------------- seeds -----
def table_seeds(df: pd.DataFrame) -> None:
    """Seed spread and the value of pooling, for two sets of runs.

    Two spreads get measured in this project and they are not interchangeable.
    The *sweep* configuration (d_model 256) is the one every ablation was run
    with, so its spread is the noise floor those deltas must be read against.
    The *submitted* configuration (d_model 128, fitted by the `final` stage) is
    the one actually pooled, so its members are the ones whose pooled score can
    honestly be put next to them. Reporting the sweep spread beside the
    submitted pool -- which an earlier version of this table did -- implies the
    pool was formed from runs that in fact never entered it.
    """
    blocks = []
    for stage, note in [("seed", "sweep configuration"),
                        ("final", "submitted configuration")]:
        rows = []
        for tag, label in [("gru", "Recurrent network (GRU)"),
                           ("transformer", "Transformer, learned positions"),
                           ("rotary", "Transformer, rotary positions")]:
            if stage == "seed":
                sub = df[df.name == f"seed_{tag}"]
                pooled = None
            else:
                sub = df[df.name.str.startswith(f"final_{tag}_s")]
                pooled = one(df, f"final_pool_{tag}")
            if sub.empty:
                continue
            rows.append((label, len(sub), float(sub.log_loss.mean()),
                         float(sub.log_loss.std()), float(sub.log_loss.min()),
                         pooled))
        if rows:
            blocks.append((note, rows))
    if not blocks:
        return
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Model & Seeds & Mean & $\pm$ & Best single & Pooled" + EOL, r"\midrule"]
    for i, (note, rows) in enumerate(blocks):
        if i:
            lines.append(r"\addlinespace")
        lines.append(r"\multicolumn{6}{l}{\itshape " + note + r"}" + EOL)
        for label, n, mean, sd, best, pooled in rows:
            lines.append(f"\\quad {label} & {n} & {fmt(mean)} & {fmt(sd)} & "
                         f"{fmt(best)} & {fmt(pooled)}" + EOL)
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("table_seeds.tex", "\n".join(lines))


# ----------------------------------------------------- the final blend ----
def table_final(df: pd.DataFrame) -> None:
    blend = df[df.name == "final_blend"]
    if blend.empty:
        return
    cfg = json.loads(blend.config.iloc[0])
    weights, loo = cfg.get("weights", {}), cfg.get("leave_one_out", {})
    members = [("ngram", "Smoothed $n$-gram"),
               ("gbm", "Gradient-boosted trees (all rows)"),
               ("gru", "GRU, pooled over seeds"),
               ("transformer", "Transformer (learned), pooled over seeds"),
               ("rotary", "Transformer (rotary), pooled over seeds")]
    members = [m for m in members
               if m[0] in weights or one(df, f"final_pool_{m[0]}") is not None
               or one(df, f"final_{m[0]}") is not None]
    lines = [r"\begin{tabular}{lrrr}", r"\toprule",
             r"Member & Alone & Weight & Cost of removing it" + EOL, r"\midrule"]
    for key, label in members:
        alone = one(df, f"final_pool_{key}")
        if alone is None:
            alone = one(df, f"final_{key}")
        drop = loo.get(key)
        lines.append(f"{label} & {fmt(alone)} & {weights.get(key, 0.0):.3f} & "
                     f"{'--' if drop is None else format(drop, '+.4f')}" + EOL)
    ci = cfg.get("ci95", [])
    ci_txt = f"95\\% CI [{ci[0]:.4f}, {ci[1]:.4f}]" if len(ci) == 2 else ""
    lines += [r"\midrule",
              r"\textbf{Weighted blend} & \textbf{" + fmt(float(blend.log_loss.iloc[0]))
              + r"} & \multicolumn{2}{r}{" + ci_txt + r"}" + EOL,
              r"\bottomrule", r"\end{tabular}"]
    write("table_final.tex", "\n".join(lines))


# ---------------------------------------------------------- ablations -----
def table_ablations(df: pd.DataFrame) -> None:
    groups = [
        ("Context length (tabular model)", {
            "A1_gbm_lags4": "last 4 events",
            "A1_gbm_lags8": "last 8 events",
            "A1_gbm_full": "last 16 events (reference)",
            "A1_gbm_lags32": "last 32 events",
        }),
        ("Attention window (Transformer)", {
            "A1_trf_ctx2": "2 steps",
            "A1_trf_ctx8": "8 steps",
            "A1_trf_ctx32": "32 steps",
            "A1_trf_ctxNone": "full prefix (reference)",
        }),
        ("Feature groups (tabular model)", {
            "A_feat_full": "all (reference)",
            "A_feat_no_aggregate": "without aggregate history",
            "A_feat_no_time": "without timing",
            "A_feat_no_severity": "without severity",
            "A_feat_events_only": "event lags only",
            "A_feat_with_sensors": "with sensor readings",
            "A_feat_with_decoys": "with sensors and decoy columns",
        }),
        ("Inputs to the recurrent model", {
            "A_gru_inputs_events+time+severity": "events, gaps, severity (reference)",
            "A_gru_inputs_events+time": "events and gaps",
            "A_gru_inputs_events+severity": "events and severity",
            "A_gru_inputs_events_only": "events only",
        }),
        ("Architecture", {
            "A6_arch_gru": "GRU (reference)",
            # The MPS row is kept in the table, labelled, because the report
            # discusses it: it is a backend artefact, not an architecture result.
            "A6_arch_lstm": "LSTM, Metal backend$^{\\dagger}$",
            "A6_arch_lstm_cpu": "LSTM, CPU backend",
            "A6_arch_tcn": "Dilated causal convolutions",
            "A6_arch_transformer": "Transformer, learned positions",
            "A6_arch_transformer_own": "\\quad same, hand-written attention (control)",
            "A6_arch_transformer_rope": "Transformer, rotary positions",
            "A6_arch_transformer_rope_ctx32": "\\quad same, 32-step window",
        }),
        ("Positions the loss is computed on", {
            "A10_gru_lossmin0": "all positions (reference)",
            "A10_gru_lossmin45": "positions $\\geq 45$",
            "A10_gru_lossmin90": "positions $\\geq 90$",
        }),
    ]
    blocks = []
    for title, members in groups:
        present = [(k, v) for k, v in members.items() if not df[df.name == k].empty]
        if not present:
            continue
        ref_key = next((k for k, v in present if "reference" in v), present[0][0])
        ref = float(df[df.name == ref_key].log_loss.mean())
        block = [r"\multicolumn{3}{@{}l}{\itshape " + title + r"}" + EOL]
        for key, label in present:
            v = float(df[df.name == key].log_loss.mean())
            block.append(f"{label} & {fmt(v)} & {v - ref:+.4f}" + EOL)
        blocks.append(block)
    if not blocks:
        return

    # The table is long and narrow, so it is set as two halves side by side,
    # split where the two come closest to the same number of rows.
    sizes = [len(b) for b in blocks]
    split = min(range(1, len(blocks)),
                key=lambda i: abs(sum(sizes[:i]) - sum(sizes[i:]))) if len(blocks) > 1 else 1

    def half(part) -> list[str]:
        # Variants are indented under the italic title of their study.
        out = [r"\begin{tabular}[t]{@{\hspace{0.9em}}lrr@{}}", r"\toprule",
               r"\multicolumn{1}{@{}l}{Study and variant} & Log loss & $\Delta$" + EOL,
               r"\midrule"]
        for i, block in enumerate(part):
            if i:
                out.append(r"\addlinespace")
            out += block
        return out + [r"\bottomrule", r"\end{tabular}"]

    lines = half(blocks[:split])
    if blocks[split:]:
        lines += [r"\hfill"] + half(blocks[split:])
    write("table_ablations.tex", "\n".join(lines))


# --------------------------------------------------------- generation -----
def table_generation() -> None:
    path = C.RESULTS_CSV.parent / "generation_diagnostics.csv"
    if not path.exists():
        return
    g = pd.read_csv(path)
    # The first five are Jensen-Shannon divergences from the real continuations.
    cols = [("decoding", "Decoding", None), ("js_unigram", "Unigram", 4),
            ("js_bigram", "Bigram", 4), ("js_trigram", "Trigram", 4),
            ("js_run_length", "Run length", 4), ("js_lag10_pairs", "Lag-10 pairs", 4),
            ("unique_4gram_ratio_gen", "Unique 4-gram", 3),
            ("duplicate_rate", "Duplicate", 3), ("ks_inter_arrival", "KS gap", 3)]
    cols = [c for c in cols if c[0] in g.columns]
    lines = [r"\begin{tabular}{l" + "r" * (len(cols) - 1) + "}", r"\toprule",
             " & ".join(c[1] for c in cols) + EOL, r"\midrule"]
    for _, r in g.iterrows():
        cells = [str(r[cols[0][0]])] + [fmt(r[k], nd) for k, _, nd in cols[1:]]
        lines.append(" & ".join(cells) + EOL)
    # The real continuations themselves: every distance is zero by definition,
    # and the two diversity columns are the values a generator should match.
    real = {"unique_4gram_ratio_gen": g["unique_4gram_ratio_real"].iloc[0]
            if "unique_4gram_ratio_real" in g.columns else None,
            "duplicate_rate": 0.0}
    cells = ["real continuations"] + [fmt(real[k], nd) if real.get(k) is not None else "--"
                                      for k, _, nd in cols[1:]]
    lines += [r"\midrule", " & ".join(cells) + EOL]
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("table_generation.tex", "\n".join(lines))


# ----------------------------------------------------- hyperparameters ----
def _span(values, nd=None) -> str:
    """`a--b` for a range, or the single value."""
    lo, hi = min(values), max(values)
    show = (lambda v: f"{v:.{nd}f}") if nd is not None else (lambda v: f"{v:g}")
    return show(lo) if lo == hi else f"{show(lo)}--{show(hi)}"


def table_hparams(df: pd.DataFrame) -> None:
    """What was tuned, over which candidates, and what was selected.

    Read from the sweep rows of the log, so the table is the record of the
    sweeps and not a description of them.
    """
    sel = selected()
    if not sel:
        return
    from eventflow.run import NGRAM_ALPHAS

    def family(prefix):
        sub = df[df.name.str.startswith(prefix)]
        return sub, [json.loads(c) for c in sub.config]

    rows = []
    ng, ng_cfg = family("ngram_order")
    if not ng.empty:
        rows.append(("Smoothed $n$-gram",
                     f"order {_span([c['order'] for c in ng_cfg])}; $\\alpha$ "
                     f"{_span(NGRAM_ALPHAS)}$^{{\\S}}$", len(ng),
                     f"order {sel['ngram_order']}, $\\alpha = {sel['ngram_alpha']:g}$",
                     ng.log_loss))
    gb, gb_cfg = family("tune_gbm")
    if not gb.empty:
        rows.append(("Gradient-boosted trees",
                     f"lr {_span([c['lr'] for c in gb_cfg])}; "
                     f"leaves {_span([c['leaves'] for c in gb_cfg])}", len(gb),
                     f"{sel['gbm_lr']:g}, {sel['gbm_leaves']} leaves", gb.log_loss))
    gr, gr_cfg = family("tune_gru")
    if not gr.empty:
        s = sel["gru"]
        rows.append(("GRU",
                     f"width {_span([c['d_model'] for c in gr_cfg])}; "
                     f"layers {_span([c['n_layers'] for c in gr_cfg])}; "
                     f"dropout {_span([c['dropout'] for c in gr_cfg], 2)}", len(gr),
                     f"{s['d_model']}, {s['n_layers']} layers, {s['dropout']:.2f}",
                     gr.log_loss))
    for prefix, key, label in [("tune_trf", "transformer", "Transformer, learned"),
                               ("tune_rotary", "rotary", "Transformer, rotary")]:
        tr, tr_cfg = family(prefix)
        if tr.empty or key not in sel:
            continue
        s = sel[key]
        lrs = [1000 * c["lr"] for c in tr_cfg]
        rows.append((label,
                     f"width {_span([c['d_model'] for c in tr_cfg])}; "
                     f"layers {_span([c['n_layers'] for c in tr_cfg])}; "
                     f"lr ({_span(lrs, 1)})$\\times 10^{{-3}}$", len(tr),
                     f"{s['d_model']}, {s['n_layers']} layers, "
                     f"${1000 * s['lr']:.1f}\\times 10^{{-3}}$", tr.log_loss))
    if not rows:
        return
    lines = [r"\begin{tabular}{llrlr}", r"\toprule",
             r"Model & Candidates & Runs & Selected & Held-out range" + EOL,
             r"\midrule"]
    for label, swept, n, chosen, scores in rows:
        lines.append(f"{label} & {swept} & {n} & {chosen} & "
                     f"{scores.min():.4f}--{scores.max():.4f}" + EOL)
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("table_hparams.tex", "\n".join(lines))


# ------------------------------------------------------------- test ------
def table_test(df: pd.DataFrame) -> None:
    """The provided test set if it has been scored, the rehearsal otherwise.

    Each row also carries the held-out score of the same member, built by the
    same recipe on the validation split, so the two estimates can be read side
    by side.

    The report \\input{}s this file unconditionally, so it must always exist.
    Until the one-shot evaluation is run it carries the dry-run numbers, clearly
    labelled as a rehearsal: they are produced by the same code path on a pseudo
    test set carved out of the training file, and they are evidence that the
    path works, not a result.
    """
    path = C.RESULTS_CSV.parent / "final_test_results.json"
    rehearsal = not path.exists()
    if rehearsal:
        path = C.RESULTS_CSV.parent / "dry_run_results.json"
    if not path.exists():
        write("table_test.tex",
              "\\emph{Neither the test evaluation nor the rehearsal has been run.}")
        return
    res = json.loads(path.read_text())
    nice = {"ngram": "Smoothed $n$-gram", "gbm": "Gradient-boosted trees",
            "gru": "Recurrent network (GRU)",
            "transformer": "Transformer, learned positions",
            "rotary": "Transformer, rotary positions",
            "ensemble": "Ensemble (submitted)"}
    held_out = {"ngram": "final_ngram", "gbm": "final_gbm", "gru": "final_pool_gru",
                "transformer": "final_pool_transformer", "rotary": "final_pool_rotary",
                "ensemble": "final_blend"}
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Model & Held-out & Test & Test acc. & Test top-3" + EOL, r"\midrule"]
    for key, label in nice.items():
        if key in res:
            r = res[key]
            lines.append(f"{label} & {fmt(one(df, held_out[key]))} & {fmt(r['log_loss'])} & "
                         f"{fmt(r['accuracy'], 3)} & {fmt(r['top3_accuracy'], 3)}" + EOL)
    lines += [r"\bottomrule", r"\end{tabular}"]
    if rehearsal:
        lines += ["", r"\vspace{0.3em}", r"{\footnotesize\itshape Rehearsal on a pseudo "
                  r"test set carved from the training file, not the provided test set.}"]
    write("table_test.tex", "\n".join(lines))


def table_seeds_slide(df: pd.DataFrame) -> None:
    """The submitted configuration's seed spread and pool, narrow enough for a slide."""
    lines = [r"\begin{tabular}{lrrr}", r"\toprule",
             r"Member & Seeds & Mean $\pm$ sd & Pooled" + EOL, r"\midrule"]
    any_row = False
    for tag, label in [("gru", "GRU"), ("transformer", "Transformer, learned"),
                       ("rotary", "Transformer, rotary")]:
        sub = df[df.name.str.startswith(f"final_{tag}_s")]
        pooled = one(df, f"final_pool_{tag}")
        if sub.empty or pooled is None:
            continue
        any_row = True
        lines.append(f"{label} & {len(sub)} & {sub.log_loss.mean():.4f} "
                     f"$\\pm$ {sub.log_loss.std():.4f} & "
                     f"\\textbf{{{pooled:.4f}}}" + EOL)
    if not any_row:
        return
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("table_seeds_slide.tex", "\n".join(lines))


def table_ablations_slide(df: pd.DataFrame) -> None:
    """The headline effect of each study, for a slide.

    The full ablation table is 38 rows; it belongs in the report and overflows a
    slide at any readable size. This keeps one comparison per study -- the one
    the talk actually makes -- and reads the numbers from the same log, so the
    deck cannot drift from the report.
    """
    picks = [
        ("History length (trees)", "A1_gbm_lags32", "A1_gbm_lags4",
         "32 lags vs 4"),
        ("Attention window", "A1_trf_ctx32", "A1_trf_ctxNone",
         "32-step window vs full prefix"),
        ("Aggregate features", "A_feat_no_aggregate", "A_feat_full",
         "drop cumulative history"),
        ("Sensors", "A_feat_with_sensors", "A_feat_full",
         "add 11 informative sensors"),
        # The decoy arm contains the sensors too, so it is read against the
        # sensor arm: the difference is what the five noise columns add.
        ("Decoys (control)", "A_feat_with_decoys", "A_feat_with_sensors",
         "add 5 known-noise columns to those"),
        ("Recurrent inputs", "A_gru_inputs_events_only",
         "A_gru_inputs_events+time+severity", "drop inter-event gaps"),
        ("Architecture", "A6_arch_transformer", "A6_arch_gru",
         "Transformer (learned positions) vs GRU"),
        ("Position encoding", "A6_arch_transformer_rope", "A6_arch_transformer",
         "rotary vs learned positions"),
        ("Convolutions", "A6_arch_tcn", "A6_arch_gru",
         "dilated causal CNN vs GRU"),
        ("Training positions", "A10_gru_lossmin90", "A10_gru_lossmin0",
         "train only on scored region"),
    ]
    lines = [r"\begin{tabular}{llr}", r"\toprule",
             r"Study & Change & $\Delta$ log loss" + EOL, r"\midrule"]
    for study, key, ref_key, what in picks:
        a, b = one(df, key), one(df, ref_key)
        if a is None or b is None:
            continue
        d = a - b
        colour = "bad" if d > 0 else "good"
        lines.append(f"{study} & {what} & \\textcolor{{{colour}}}{{{d:+.4f}}}" + EOL)
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("table_ablations_slide.tex", "\n".join(lines))


if __name__ == "__main__":
    frame = load()
    print(f"{len(frame)} logged runs")
    table_baselines(frame)
    table_main(frame)
    table_seeds(frame)
    table_seeds_slide(frame)
    table_final(frame)
    table_ablations(frame)
    table_ablations_slide(frame)
    table_hparams(frame)
    table_generation()
    table_test(frame)
