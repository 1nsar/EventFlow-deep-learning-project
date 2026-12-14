"""Single, final evaluation on the provided test set.

This is the only place in the project that reads `eventflow_test.csv` and
`eventflow_test_labels.csv`. Everything else -- feature design, architecture
choice, hyperparameters, calibration, blend weights -- was decided on splits of
the training file alone.

Each test history ends immediately before the event to be predicted, so the
prediction is made from the last row of each test sequence.

Because the real evaluation happens exactly once, the same code path can first
be rehearsed on a pseudo test set carved out of the training file:

    PYTHONPATH=. python3 -m eventflow.final_test --dry-run   # rehearsal
    PYTHONPATH=. python3 -m eventflow.final_test             # the real thing

The rehearsal writes `experiments/dry_run_results.json` and may be repeated
freely: it never touches the provided test files.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from .evaluate import (
    accuracy,
    apply_temperature,
    bootstrap_ci,
    fit_temperature,
    log_loss,
    top_k_accuracy,
)
from .features import SPECS
from .models import GBMModel, NeuralConfig, NeuralModel, NGramModel
from .models.ensemble import LogProbEnsemble, pool_log_probs


def _pseudo_test(train: D.SequenceData, seqs: np.ndarray, rng: np.random.Generator):
    """Carve a test-shaped problem out of training sequences.

    Each chosen sequence is truncated at a random cut in the range the real test
    set uses, and the event at the cut becomes the label. The result has the
    shape of the provided test set: one prediction per sequence, made from the
    last row of a prefix. Prefixes run from 90 to 249 events and not to 250,
    because a training history has at most 250 events and one must be left over
    to be the label.
    """
    frames, label_by_id = [], {}
    for s in seqs:
        start, end = train.starts[s], train.ends[s]
        hi = min(end - start - 1, 250)
        if hi <= C.MIN_EVAL_POS:
            continue
        cut = int(rng.integers(C.MIN_EVAL_POS, hi))     # prefix length
        frames.append(train.frame.iloc[start : start + cut].copy())
        # The label is keyed by sequence id, so a skipped sequence cannot shift
        # the labels of the ones that follow it.
        label_by_id[train.sequence_ids[s]] = C.EVENT_CLASSES[train.events[start + cut]]
    data = D.build(pd.concat(frames, ignore_index=True), with_target=False)
    y = D._encode_events(pd.Series([label_by_id[i] for i in data.sequence_ids]))
    return data, y


def evaluate(train, test, y_test, fit, inner, best, out, label="test") -> dict:
    """Fit every member on `fit`, blend, and score one prediction per sequence."""
    stop_seqs, calib_seqs = D.split_inner(inner)
    calib_rows = np.flatnonzero(train.eval_mask(calib_seqs))
    y_calib = train.target[calib_rows]
    last_rows = test.ends - 1          # the row each prediction is made from
    members_test, members_inner, results = {}, {}, {}

    print(f"\nrefitting the final members on {fit.sum()} training sequences")
    ngram = NGramModel(best["ngram_order"], best["ngram_alpha"]).fit(
        train, train.train_mask(fit))
    members_test["ngram"] = ngram.predict_proba(test, last_rows)
    members_inner["ngram"] = ngram.predict_proba(train, calib_rows)

    # All available rows, matching the `final` stage rather than the subsampled
    # sweep arm: the submitted model is not fitted on a subsample.
    gbm = GBMModel(SPECS["full"], max_iter=best["gbm_max_iter"],
                   learning_rate=best["gbm_lr"], max_leaf_nodes=best["gbm_leaves"],
                   max_train_rows=None)
    gbm.fit(train, train.train_mask(fit), train.train_mask(stop_seqs))
    members_inner["gbm"] = gbm.predict_proba(train, calib_rows)
    members_test["gbm"] = gbm.predict_proba(test, last_rows)

    def calibrate(tag: str) -> None:
        """One temperature per member, applied to both sides.

        Fitting the blend weights on uncalibrated members and then applying them
        to calibrated ones would optimise the blend for a sharpness its inputs
        no longer have.
        """
        t = fit_temperature(members_inner[tag], y_calib)
        members_inner[tag] = apply_temperature(members_inner[tag], t)
        members_test[tag] = apply_temperature(members_test[tag], t)
        results[tag] = {
            "log_loss": round(log_loss(members_test[tag], y_test), 5),
            "accuracy": round(accuracy(members_test[tag], y_test), 5),
            "top3_accuracy": round(top_k_accuracy(members_test[tag], y_test, 3), 5),
            "temperature": round(t, 4),
        }

    calibrate("ngram")
    calibrate("gbm")

    # The deep members are pooled over training seeds: the `final` stage showed
    # that pooling seeds of one architecture is worth more than blending
    # single-seed models of different kinds. Each seed is calibrated before
    # pooling, because their temperatures differ.
    final_cfg = best["final"]
    seed_sets = {"gru": final_cfg["gru_seeds"],
                 "transformer": final_cfg["trf_seeds"],
                 "rotary": final_cfg["rotary_seeds"]}
    deep = [("gru", best["gru"]), ("transformer", best["transformer"]),
            ("rotary", best["rotary"])]
    for tag, base in deep:
        test_probs, inner_probs = [], []
        for sd in seed_sets[tag]:
            model = NeuralModel(NeuralConfig(**base, seed=int(sd))).fit(
                train, fit, stop_seqs, verbose=False)
            p_inner = model.predict_proba(train, calib_rows)
            t = fit_temperature(p_inner, y_calib)
            inner_probs.append(apply_temperature(p_inner, t))
            test_probs.append(apply_temperature(model.predict_proba(test, last_rows), t))
            print(f"  {tag} seed {sd}: early-stopping log loss "
                  f"{model.best_inner_:.4f}, T={t:.3f}", flush=True)
        members_inner[tag] = pool_log_probs(inner_probs)
        members_test[tag] = pool_log_probs(test_probs)
        results[tag] = {
            "log_loss": round(log_loss(members_test[tag], y_test), 5),
            "accuracy": round(accuracy(members_test[tag], y_test), 5),
            "top3_accuracy": round(top_k_accuracy(members_test[tag], y_test, 3), 5),
            "seeds": [int(x) for x in seed_sets[tag]],
        }

    names = list(members_test)
    ens = LogProbEnsemble(names).fit([members_inner[n] for n in names], y_calib)
    p_ens = ens.predict_proba([members_test[n] for n in names])
    results["ensemble"] = {
        "log_loss": round(log_loss(p_ens, y_test), 5),
        "accuracy": round(accuracy(p_ens, y_test), 5),
        "top3_accuracy": round(top_k_accuracy(p_ens, y_test, 3), 5),
        "weights": ens.report(),
        "n_eval": int(len(y_test)),
    }

    print(f"\n=== {label.upper()} RESULTS ===")
    print(pd.DataFrame(results).T.to_string())
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwritten to {C.rel(out)}")
    return {"results": results, "probabilities": p_ens}


def interval(n_boot: int = 2000) -> None:
    """Bootstrap interval for the test score, from the saved probabilities.

    Nothing is refitted and the test files are not predicted again: the
    probabilities saved by the one evaluation are resampled, one prediction per
    sequence, against the labels. With 900 test
    sequences the interval is wide, and the report quotes it next to the score
    so that the score is not read more precisely than it can be.
    """
    path = C.ARTIFACT_DIR / "test_probabilities.npy"
    if not path.exists():
        raise SystemExit(f"{C.rel(path)} not found. It is written by the one evaluation and "
                         "is not committed (artifacts/ is git-ignored).")
    probs = np.load(path)
    _, y = D.load_test()
    lo, hi = bootstrap_ci(probs, y, np.arange(len(y)), n_boot=n_boot)
    out = {"log_loss": round(log_loss(probs, y), 5),
           "ci_low": round(lo, 4), "ci_high": round(hi, 4),
           "n_boot": n_boot, "n_eval": int(len(y))}
    print(json.dumps(out))
    (C.RESULTS_CSV.parent / "final_test_interval.json").write_text(json.dumps(out, indent=2))


def main(force: bool = False, dry_run: bool = False) -> None:
    best = json.loads((C.RESULTS_CSV.parent / "selected_config.json").read_text())
    # `--stage select` rewrites the file without the seeds of the submitted
    # model, and `--stage final` puts them back. Scoring without them would
    # quietly evaluate single-seed members instead of the pooled ones, so stop.
    missing = [k for k in ("gru", "transformer", "rotary", "final") if k not in best]
    missing += [f"final.{k}" for k in ("gru_seeds", "trf_seeds", "rotary_seeds")
                if k not in best.get("final", {})]
    if missing:
        raise SystemExit(
            "experiments/selected_config.json has no " + ", ".join(missing) + ".\n"
            "Run `python3 -m eventflow.run --stage final` first: it records the seeds "
            "of the submitted model."
        )
    print("using selected configuration:", json.dumps(best))
    train = D.load_train()

    if dry_run:
        # A rehearsal on training sequences shaped like the test set. The point
        # is to exercise this exact code path before the one evaluation that
        # cannot be repeated; the number it produces is a sanity check, not a
        # result, because only one position per sequence is scored.
        fit, inner, val = D.holdout_split(train.n_seq)
        rng = np.random.default_rng(C.RANDOM_STATE)
        test, y_test = _pseudo_test(train, np.flatnonzero(val), rng)
        print(f"rehearsal: {test.n_seq} pseudo-test sequences carved from the "
              f"validation split, prefixes {test.lengths.min()}-{test.lengths.max()}")
        evaluate(train, test, y_test, fit, inner, best,
                 C.RESULTS_CSV.parent / "dry_run_results.json", label="dry run")
        return

    out = C.RESULTS_CSV.parent / "final_test_results.json"
    if out.exists() and not force:
        raise SystemExit(
            f"{C.rel(out)} already exists.\n"
            "The test set is a one-shot evaluation: scoring it again after seeing the\n"
            "first result would let it influence the final model, which the brief\n"
            "forbids. Delete the file deliberately, or pass --force, if you really\n"
            "intend to re-evaluate (and say so in the report)."
        )

    test, y_test = D.load_test()
    print(f"train {train.n_seq} sequences / test {test.n_seq} sequences")
    # Everything is used for fitting except a tenth kept for early stopping and
    # calibration. The test labels never enter any fitting decision.
    fit, inner, _ = D.holdout_split(train.n_seq, val_frac=0.0, inner_frac=0.10)
    got = evaluate(train, test, y_test, fit, inner, best, out)
    C.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(C.ARTIFACT_DIR / "test_probabilities.npy", got["probabilities"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Final, one-shot test-set evaluation")
    ap.add_argument("--force", action="store_true",
                    help="re-evaluate even though a result already exists")
    ap.add_argument("--dry-run", action="store_true",
                    help="rehearse on a pseudo test set carved out of the training file")
    ap.add_argument("--interval", action="store_true",
                    help="bootstrap interval from the saved test probabilities; refits nothing")
    args = ap.parse_args()
    C.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    if args.interval:
        interval()
    else:
        main(force=args.force, dry_run=args.dry_run)
