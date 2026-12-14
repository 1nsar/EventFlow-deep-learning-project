"""Experiment stages.

    python -m eventflow.run --stage baselines
    python -m eventflow.run --stage models
    python -m eventflow.run --stage tune
    python -m eventflow.run --stage select
    python -m eventflow.run --stage noise
    python -m eventflow.run --stage ablations
    python -m eventflow.run --stage seeds
    python -m eventflow.run --stage cv
    python -m eventflow.run --stage final

Every stage appends to `experiments/results.csv` and can be re-run, but they
are not independent: `select` reads the rows `tune` wrote, and `cv` and `final`
read the configuration `select` froze. `scripts/run_all.sh` runs them in the
order they need. The test set is scored by `eventflow.final_test`, not here.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np

from . import config as C
from . import data as D
from .experiment import run_experiment, summarise
from .features import SPECS
from .models import GBMModel, NeuralConfig, NeuralModel, NGramModel


# Rows used to fit the gradient-boosting model in the sweeps. Full data is
# used once, in `stage_models`, to measure what the subsample costs.
GBM_SAMPLE = 400_000

# Smoothing strengths tried for each n-gram order; the winner is picked on `inner`.
NGRAM_ALPHAS = (1, 3, 10, 30, 100, 300, 1000, 3000)


def _split(dataset, seed=C.RANDOM_STATE):
    return D.holdout_split(dataset.n_seq, seed=seed)


# ------------------------------------------------------------- baselines ---
def stage_baselines(dataset) -> None:
    """Reference points: the two trivial models, the count-based ladder, and a
    reproduction of the provided template (current row only)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    from .evaluate import log_loss

    fit, inner, val = _split(dataset)
    val_rows = np.flatnonzero(dataset.eval_mask(val))
    y = dataset.target[val_rows]
    print(f"\n[baselines]  {len(val_rows):,} evaluation rows")

    # uniform
    p = np.full((len(val_rows), C.N_CLASSES), 1.0 / C.N_CLASSES)
    print(f"  {'uniform':46s} log loss {log_loss(p, y):.4f}")

    # class prior fitted on the training sequences
    tr = np.flatnonzero(dataset.train_mask(fit))
    prior = np.bincount(dataset.target[tr], minlength=C.N_CLASSES) / len(tr)
    print(f"  {'class prior':46s} log loss {log_loss(np.tile(prior, (len(val_rows), 1)), y):.4f}")

    # n-gram ladder, smoothing chosen on the inner split
    for order in range(1, 6):
        best = (float("inf"), None)
        inner_rows = np.flatnonzero(dataset.eval_mask(inner))
        for alpha in NGRAM_ALPHAS:
            m = NGramModel(order, float(alpha)).fit(dataset, dataset.train_mask(fit))
            s = log_loss(m.predict_proba(dataset, inner_rows), dataset.target[inner_rows])
            if s < best[0]:
                best = (s, alpha)
        run_experiment(
            f"ngram_order{order}",
            NGramModel(order, float(best[1])),
            dataset, fit, inner, val,
            config={"order": order, "alpha": best[1]},
        )

    # the provided template: multinomial logistic regression on the current row
    frame = dataset.frame
    cat = [c for c in ["event_type", "subsystem", "shift_code", "operator_group",
                       "device_family", "firmware_channel"] if c in frame.columns]
    num = [c for c in C.ALL_SENSORS if c in frame.columns]
    pre = ColumnTransformer([
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scaler", StandardScaler())]), num),
    ])
    # 1000 iterations, not the template's default: the baseline we compare
    # against should be the best version of itself, so that the gap we report is
    # the gap due to the representation and not due to an unconverged fit.
    pipe = Pipeline([("preprocess", pre),
                     ("model", LogisticRegression(max_iter=1000, n_jobs=-1))])
    t0 = time.time()
    tr_rows = np.flatnonzero(dataset.train_mask(fit))
    rng = np.random.default_rng(C.RANDOM_STATE)
    sample = rng.choice(tr_rows, min(400_000, len(tr_rows)), replace=False)
    with warnings.catch_warnings():
        # lbfgs overflows harmlessly on the one-hot block before it settles
        warnings.simplefilter("ignore")
        pipe.fit(frame.iloc[sample][cat + num], dataset.target[sample])
    raw = pipe.predict_proba(frame.iloc[val_rows][cat + num])
    p = np.zeros((len(val_rows), C.N_CLASSES))
    p[:, pipe.named_steps["model"].classes_.astype(int)] = raw
    p = np.clip(p, 1e-12, None)
    p /= p.sum(1, keepdims=True)

    # Logged like every other model, because the report cites results.csv and a
    # baseline that only ever appeared on stdout cannot be checked.
    from .experiment import ExperimentResult, log_result
    from .evaluate import (accuracy, apply_temperature, expected_calibration_error,
                           fit_temperature, top_k_accuracy)
    inner_rows_t = np.flatnonzero(dataset.eval_mask(inner))
    p_inner = pipe.predict_proba(frame.iloc[inner_rows_t][cat + num])
    pi = np.zeros((len(inner_rows_t), C.N_CLASSES))
    pi[:, pipe.named_steps["model"].classes_.astype(int)] = p_inner
    pi = np.clip(pi, 1e-12, None)
    pi /= pi.sum(1, keepdims=True)
    temp = fit_temperature(pi, dataset.target[inner_rows_t])
    p_cal = apply_temperature(p, temp)
    secs = time.time() - t0
    log_result(ExperimentResult(
        name="template_logreg", model="LogisticRegression", fold=0, seed=C.RANDOM_STATE,
        n_eval=len(val_rows), log_loss_raw=round(log_loss(p, y), 5),
        log_loss=round(log_loss(p_cal, y), 5), temperature=round(temp, 4),
        accuracy=round(accuracy(p_cal, y), 5),
        top3_accuracy=round(top_k_accuracy(p_cal, y, 3), 5),
        ece=round(expected_calibration_error(p_cal, y), 5),
        fit_seconds=round(secs, 1),
        config=json.dumps({"columns": "current row only", "n_cat": len(cat),
                           "n_num": len(num), "max_iter": 1000}, sort_keys=True),
    ))
    print(f"  {'template logistic regression (current row)':46s} "
          f"log loss {log_loss(p_cal, y):.4f}  [{secs:.0f}s]")

    # Two trivial baselines, logged for the same reason.
    for nm, probs in [("uniform", np.full((len(val_rows), C.N_CLASSES), 1.0 / C.N_CLASSES)),
                      ("class_prior", np.tile(prior, (len(val_rows), 1)))]:
        log_result(ExperimentResult(
            name=nm, model="Trivial", fold=0, seed=C.RANDOM_STATE, n_eval=len(val_rows),
            log_loss_raw=round(log_loss(probs, y), 5), log_loss=round(log_loss(probs, y), 5),
            temperature=1.0, accuracy=round(accuracy(probs, y), 5),
            top3_accuracy=round(top_k_accuracy(probs, y, 3), 5),
            ece=round(expected_calibration_error(probs, y), 5), fit_seconds=0.0,
            config=json.dumps({"kind": nm}, sort_keys=True),
        ))


# ------------------------------------------------------------ main models --
def stage_models(dataset, seeds=(2210,)) -> None:
    fit, inner, val = _split(dataset)
    print(f"\n[models]  fit {fit.sum()} / inner {inner.sum()} / val {val.sum()} sequences")

    run_experiment(
        "gbm_full",
        GBMModel(SPECS["full"], max_iter=500, learning_rate=0.06, max_leaf_nodes=63,
                 max_train_rows=None),
        dataset, fit, inner, val,
        config={"spec": "full", "max_iter": 500, "lr": 0.06, "leaves": 63, "rows": "all"},
    )
    # Same model on the 400k-row subsample the sweeps use, so the ablation
    # numbers can be read against a like-for-like reference.
    run_experiment(
        "gbm_full_sample",
        GBMModel(SPECS["full"], max_iter=500, learning_rate=0.06, max_leaf_nodes=63,
                 max_train_rows=GBM_SAMPLE),
        dataset, fit, inner, val,
        config={"spec": "full", "rows": GBM_SAMPLE},
    )

    for seed in seeds:
        run_experiment(
            "gru",
            NeuralModel(NeuralConfig(kind="gru", d_model=256, n_layers=2, seed=seed)),
            dataset, fit, inner, val, seed=seed,
            config={"kind": "gru", "d_model": 256, "n_layers": 2},
        )
        run_experiment(
            "transformer",
            NeuralModel(NeuralConfig(kind="transformer", d_model=192, n_layers=4,
                                     n_heads=4, lr=1.2e-3, max_epochs=60, seed=seed)),
            dataset, fit, inner, val, seed=seed,
            config={"kind": "transformer", "d_model": 192, "n_layers": 4},
        )


# ----------------------------------------------------------------- tuning --
def stage_tune(dataset) -> None:
    """Small, explicit sweeps over the hyperparameters that matter most."""
    fit, inner, val = _split(dataset)
    print("\n[tune] gradient boosting")
    for lr, leaves in [(0.06, 31), (0.06, 63), (0.06, 127), (0.03, 63), (0.12, 63)]:
        run_experiment(
            f"tune_gbm_lr{lr}_leaves{leaves}",
            GBMModel(SPECS["full"], max_iter=600, learning_rate=lr, max_leaf_nodes=leaves,
                     max_train_rows=GBM_SAMPLE),
            dataset, fit, inner, val,
            config={"lr": lr, "leaves": leaves},
        )

    print("\n[tune] recurrent model")
    for d, layers, dropout in [(128, 2, 0.15), (256, 2, 0.15), (384, 2, 0.2), (256, 3, 0.2), (256, 1, 0.1)]:
        run_experiment(
            f"tune_gru_d{d}_l{layers}_do{dropout}",
            NeuralModel(NeuralConfig(kind="gru", d_model=d, n_layers=layers, dropout=dropout)),
            dataset, fit, inner, val,
            config={"d_model": d, "n_layers": layers, "dropout": dropout},
        )

    print("\n[tune] transformer")
    for d, layers, lr in [(128, 4, 1e-3), (192, 4, 1.2e-3), (256, 4, 1e-3), (192, 6, 1e-3), (192, 2, 1.5e-3)]:
        run_experiment(
            f"tune_trf_d{d}_l{layers}_lr{lr}",
            NeuralModel(NeuralConfig(kind="transformer", d_model=d, n_layers=layers,
                                     lr=lr, max_epochs=60)),
            dataset, fit, inner, val,
            config={"d_model": d, "n_layers": layers, "lr": lr},
        )

    stage_tune_rotary(dataset)


def stage_tune_rotary(dataset) -> None:
    """The Transformer again, with rotary instead of learned absolute positions.

    The architecture ablation found that this one change moves the Transformer
    from the weakest deep model to the strongest (`scripts/course_architectures.py`).
    The sweep is deliberately small: the reference size, the size the learned-
    position sweep preferred, and a narrower one.
    """
    fit, inner, val = _split(dataset)
    print("\n[tune] transformer, rotary positions")
    for d, layers, lr in [(192, 4, 1.2e-3), (192, 6, 1e-3), (128, 4, 1e-3)]:
        run_experiment(
            f"tune_rotary_d{d}_l{layers}_lr{lr}",
            NeuralModel(NeuralConfig(kind="transformer", pos_encoding="rotary",
                                     d_model=d, n_layers=layers, lr=lr, max_epochs=60)),
            dataset, fit, inner, val,
            config={"d_model": d, "n_layers": layers, "lr": lr, "pos_encoding": "rotary"},
        )


# -------------------------------------------------------------- ablations --
def stage_ablations(dataset, best_gru: dict | None = None) -> None:
    """One factor at a time, each against the matching full configuration."""
    fit, inner, val = _split(dataset)
    gru_kwargs = best_gru or {"kind": "gru", "d_model": 256, "n_layers": 2}

    print("\n[A1] context length -- tabular model")
    for spec_name in ["lags4", "lags8", "full", "lags32"]:
        run_experiment(
            f"A1_gbm_{spec_name}", GBMModel(SPECS[spec_name], max_iter=500, learning_rate=0.06, max_train_rows=GBM_SAMPLE),
            dataset, fit, inner, val, config={"ablation": "A1", "spec": spec_name},
        )

    print("\n[A1] context length -- attention window for the transformer")
    # `max_context=c` allows attending to c steps back *plus* the current one,
    # so the labels below are the true window sizes.
    for ctx in [1, 7, 31, None]:
        run_experiment(
            f"A1_trf_ctx{ctx + 1 if ctx is not None else 'None'}",
            NeuralModel(NeuralConfig(kind="transformer", d_model=192, n_layers=4,
                                     lr=1.2e-3, max_epochs=60, max_context=ctx)),
            dataset, fit, inner, val, config={"ablation": "A1", "max_context": ctx},
        )

    print("\n[A2-A5, A8, A9] feature groups -- tabular model")
    for spec_name in ["full", "no_aggregate", "no_time", "no_severity",
                      "events_only", "with_sensors", "with_decoys"]:
        run_experiment(
            f"A_feat_{spec_name}", GBMModel(SPECS[spec_name], max_iter=500, learning_rate=0.06, max_train_rows=GBM_SAMPLE),
            dataset, fit, inner, val, config={"ablation": "features", "spec": spec_name},
        )

    print("\n[A2/A5] inputs to the recurrent model")
    for tag, kw in [
        ("events+time+severity", {}),
        ("events+time", {"use_severity": False}),
        ("events+severity", {"use_time": False}),
        ("events_only", {"use_time": False, "use_severity": False}),
    ]:
        run_experiment(
            f"A_gru_inputs_{tag}",
            NeuralModel(NeuralConfig(**{**gru_kwargs, **kw})),
            dataset, fit, inner, val, config={"ablation": "inputs", "variant": tag},
        )

    print("\n[A6] architecture at a matched parameter budget")
    for tag, cfg in [
        ("gru", NeuralConfig(kind="gru", d_model=256, n_layers=2)),
        ("lstm", NeuralConfig(kind="lstm", d_model=224, n_layers=2)),
        ("transformer", NeuralConfig(kind="transformer", d_model=192, n_layers=4,
                                     lr=1.2e-3, max_epochs=60)),
    ]:
        run_experiment(f"A6_arch_{tag}", NeuralModel(cfg), dataset, fit, inner, val,
                       config={"ablation": "A6", "arch": tag})

    print("\n[A10] weighting the loss towards the evaluated positions")
    for min_pos in [0, 45, 90]:
        run_experiment(
            f"A10_gru_lossmin{min_pos}",
            NeuralModel(NeuralConfig(**gru_kwargs, loss_min_pos=min_pos)),
            dataset, fit, inner, val, config={"ablation": "A10", "loss_min_pos": min_pos},
        )


# --------------------------------------------------------------------- cv --
def stage_cv(dataset, seeds=(2210, 7, 1234)) -> None:
    """Five-fold cross-validation of the final candidates, plus the ensemble."""
    from .models.ensemble import LogProbEnsemble
    from .evaluate import apply_temperature, log_loss

    sel_path = C.RESULTS_CSV.parent / "selected_config.json"
    if sel_path.exists():
        sel = json.loads(sel_path.read_text())
        print(f"[cv] using the selected configuration from {sel_path.name}")
    else:
        sel = {"ngram_order": 4, "ngram_alpha": 30.0, "gbm_lr": 0.06, "gbm_leaves": 63,
               "gbm_max_iter": 500,
               "gru": {"kind": "gru", "d_model": 256, "n_layers": 2},
               "transformer": {"kind": "transformer", "d_model": 192, "n_layers": 4,
                               "lr": 1.2e-3, "max_epochs": 60}}
        print("[cv] selected_config.json not found -- using defaults")

    fold = D.make_folds(dataset.n_seq)
    ens_scores = []
    for k in range(C.N_FOLDS):
        fit, inner, val = D.fold_split(fold, k)
        _, calib_seqs = D.split_inner(inner, seed=C.RANDOM_STATE)
        print(f"\n[cv] fold {k}  fit {fit.sum()} / inner {inner.sum()} / val {val.sum()}")
        members_val, members_inner = {}, {}
        calib_rows = np.flatnonzero(dataset.eval_mask(calib_seqs))
        val_rows = np.flatnonzero(dataset.eval_mask(val))

        specs = [
            ("ngram", lambda: NGramModel(sel["ngram_order"], sel["ngram_alpha"]), {}),
            ("gbm", lambda: GBMModel(SPECS["full"], max_iter=sel["gbm_max_iter"],
                                     learning_rate=sel["gbm_lr"],
                                     max_leaf_nodes=sel["gbm_leaves"],
                                     max_train_rows=GBM_SAMPLE), {}),
            ("gru", lambda: NeuralModel(NeuralConfig(**sel["gru"], seed=seeds[0])), {}),
            ("transformer", lambda: NeuralModel(
                NeuralConfig(**sel["transformer"], seed=seeds[0])), {}),
        ]
        if "rotary" in sel:
            specs.append(("rotary", lambda: NeuralModel(
                NeuralConfig(**sel["rotary"], seed=seeds[0])), {}))
        for tag, factory, cfg in specs:
            model = factory()
            res, p, _ = run_experiment(
                f"cv_{tag}", model, dataset, fit, inner, val,
                fold=k, config={"cv": True, **cfg}, return_probs=True,
            )
            members_val[tag] = p
            # Same temperature on both sides: the weights must be fitted on the
            # scale they will be applied to.
            members_inner[tag] = apply_temperature(
                model.predict_proba(dataset, calib_rows), res.temperature
            )

        names = list(members_val)
        ens = LogProbEnsemble(names).fit(
            [members_inner[n] for n in names], dataset.target[calib_rows]
        )
        p_ens = ens.predict_proba([members_val[n] for n in names])
        score = log_loss(p_ens, dataset.target[val_rows])
        ens_scores.append(score)
        print(f"  {'ensemble':46s} log loss {score:.4f}   weights {ens.report()}")

        from .experiment import (
            ExperimentResult, log_result, _code_version, _device_name,
        )
        from datetime import datetime, timezone
        from .evaluate import accuracy, expected_calibration_error, top_k_accuracy

        log_result(ExperimentResult(
            name="cv_ensemble", model="LogProbEnsemble", fold=k, seed=seeds[0],
            n_eval=len(val_rows), log_loss_raw=round(score, 5), log_loss=round(score, 5),
            temperature=1.0,
            accuracy=round(accuracy(p_ens, dataset.target[val_rows]), 5),
            top3_accuracy=round(top_k_accuracy(p_ens, dataset.target[val_rows], 3), 5),
            ece=round(expected_calibration_error(p_ens, dataset.target[val_rows]), 5),
            fit_seconds=0.0, config=json.dumps(ens.report(), sort_keys=True),
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            device=_device_name(), code_version=_code_version(),
        ))
    print(f"\n[cv] ensemble mean {np.mean(ens_scores):.4f} +/- {np.std(ens_scores):.4f}")


def stage_seeds(dataset, seeds=(2210, 7, 1234, 99, 404)) -> None:
    """Seed variability of the deep models, and the gain from averaging seeds.

    Reporting a single neural run is not evidence; this stage gives the spread
    that every deep number in the report is quoted with, and measures what a
    deep ensemble of identical architectures is worth.
    """
    from .evaluate import apply_temperature, log_loss
    from .models.ensemble import LogProbEnsemble

    fit, inner, val = _split(dataset)
    _, calib_seqs = D.split_inner(inner)
    val_rows = np.flatnonzero(dataset.eval_mask(val))
    calib_rows = np.flatnonzero(dataset.eval_mask(calib_seqs))
    y = dataset.target[val_rows]

    for tag, make in [
        ("gru", lambda s: NeuralConfig(kind="gru", d_model=256, n_layers=2, seed=s)),
        ("transformer", lambda s: NeuralConfig(kind="transformer", d_model=192, n_layers=4,
                                               lr=1.2e-3, max_epochs=60, seed=s)),
    ]:
        val_probs, inner_probs, scores = [], [], []
        for s in seeds:
            model = NeuralModel(make(s))
            res, p, _ = run_experiment(
                f"seed_{tag}", model, dataset, fit, inner, val, seed=s,
                config={"seed": s, "arch": tag}, return_probs=True,
            )
            scores.append(res.log_loss)
            val_probs.append(p)
            inner_probs.append(apply_temperature(
                model.predict_proba(dataset, calib_rows), res.temperature))
        print(f"  {tag}: {np.mean(scores):.4f} +/- {np.std(scores):.4f} over {len(seeds)} seeds")

        ens = LogProbEnsemble([str(s) for s in seeds]).fit(inner_probs, dataset.target[calib_rows])
        avg = ens.predict_proba(val_probs)
        print(f"  {tag}: {len(seeds)}-seed ensemble {log_loss(avg, y):.4f}")


def stage_select(dataset=None) -> None:
    """Freeze the configuration the final evaluation will use.

    Reads the sweep results and writes `experiments/selected_config.json`. The
    final test evaluation loads that file, so the model that is reported on the
    test set is exactly the model the validation experiments selected -- not a
    variant that drifted apart from it.
    """
    import json as _json

    import pandas as pd

    df = pd.read_csv(C.RESULTS_CSV)
    df = df.sort_values("timestamp").drop_duplicates(["name", "fold", "seed"], keep="last")

    def best_of(prefix: str):
        sub = df[df.name.str.startswith(prefix)]
        if sub.empty:
            return None
        row = sub.loc[sub.log_loss.idxmin()]
        return row["name"], _json.loads(row["config"]), float(row["log_loss"])

    selected = {}

    ng = df[df.name.str.startswith("ngram_order")]
    if not ng.empty:
        row = ng.loc[ng.log_loss.idxmin()]
        cfg = _json.loads(row["config"])
        selected["ngram_order"] = int(cfg["order"])
        selected["ngram_alpha"] = float(cfg["alpha"])
        print(f"  n-gram      order {selected['ngram_order']}, "
              f"alpha {selected['ngram_alpha']}  ({row['log_loss']:.4f})")

    g = best_of("tune_gbm")
    if g:
        _, cfg, score = g
        selected["gbm_lr"] = float(cfg["lr"])
        selected["gbm_leaves"] = int(cfg["leaves"])
        selected["gbm_max_iter"] = 600
        print(f"  boosting    lr {cfg['lr']}, leaves {cfg['leaves']}  ({score:.4f})")
    else:
        selected.update(gbm_lr=0.06, gbm_leaves=63, gbm_max_iter=500)

    r = best_of("tune_gru")
    if r:
        _, cfg, score = r
        selected["gru"] = {"kind": "gru", "d_model": int(cfg["d_model"]),
                           "n_layers": int(cfg["n_layers"]), "dropout": float(cfg["dropout"])}
        print(f"  recurrent   {cfg}  ({score:.4f})")
    else:
        selected["gru"] = {"kind": "gru", "d_model": 256, "n_layers": 2}

    t = best_of("tune_trf")
    if t:
        _, cfg, score = t
        selected["transformer"] = {"kind": "transformer", "d_model": int(cfg["d_model"]),
                                   "n_layers": int(cfg["n_layers"]), "lr": float(cfg["lr"]),
                                   "max_epochs": 60}
        print(f"  transformer {cfg}  ({score:.4f})")
    else:
        selected["transformer"] = {"kind": "transformer", "d_model": 192, "n_layers": 4,
                                   "lr": 1.2e-3, "max_epochs": 60}

    ro = best_of("tune_rotary")
    if ro:
        _, cfg, score = ro
        selected["rotary"] = {"kind": "transformer", "pos_encoding": "rotary",
                              "d_model": int(cfg["d_model"]),
                              "n_layers": int(cfg["n_layers"]), "lr": float(cfg["lr"]),
                              "max_epochs": 60}
        print(f"  rotary      {cfg}  ({score:.4f})")

    path = C.RESULTS_CSV.parent / "selected_config.json"
    path.write_text(_json.dumps(selected, indent=2))
    print(f"\nwrote {C.rel(path)}")
    print("  this file no longer has the seeds and blend weights of the submitted "
          "model:\n  run --stage final before the test evaluation")



def _selected() -> dict:
    """The configuration frozen by `--stage select`."""
    path = C.RESULTS_CSV.parent / "selected_config.json"
    if not path.exists():
        raise SystemExit("run `--stage select` first: experiments/selected_config.json is missing")
    return json.loads(path.read_text())


def stage_final(dataset, gru_seeds=(2210, 7, 1234, 99, 404),
                trf_seeds=(2210, 7, 1234),
                rotary_seeds=(2210, 7, 1234, 99, 404)) -> None:
    """The submitted model: seed-pooled deep members blended with the others.

    The `seeds` stage showed that pooling five seeds of one architecture is
    worth more than blending four single-seed models of different kinds
    (1.4413 against 1.4459), because the seed-to-seed variation is genuinely
    independent noise while the architectures partly agree. This stage
    therefore treats each architecture as *one* member, pooled over seeds, and
    fits the blend weights over those pooled members.

    Everything is fitted on the same `fit` sequences, the blend weights on the
    calibration half of `inner`, and the number is reported on `val`. No
    parameter, stopping epoch, temperature or blend weight is fitted on `val`;
    the hyperparameters, though, were chosen by the sweeps on that same split,
    which is the optimism the report quantifies with cross-validation.
    """
    from .evaluate import (
        accuracy,
        apply_temperature,
        bootstrap_ci,
        expected_calibration_error,
        log_loss,
        top_k_accuracy,
    )
    from .experiment import ExperimentResult, log_result
    from .models.ensemble import LogProbEnsemble, pool_log_probs

    sel = _selected()
    fit, inner, val = _split(dataset)
    _, calib_seqs = D.split_inner(inner)
    val_rows = np.flatnonzero(dataset.eval_mask(val))
    calib_rows = np.flatnonzero(dataset.eval_mask(calib_seqs))
    y, y_calib = dataset.target[val_rows], dataset.target[calib_rows]
    print(f"\n[final] fit {fit.sum()} / inner {inner.sum()} / val {val.sum()}  "
          f"({len(val_rows):,} scored rows, {len(calib_rows):,} for the weights)")

    members_val: dict[str, np.ndarray] = {}
    members_calib: dict[str, np.ndarray] = {}

    def add_single(tag: str, model, cfg: dict) -> None:
        res, p_val, _ = run_experiment(
            f"final_{tag}", model, dataset, fit, inner, val,
            config={"final": True, **cfg}, return_probs=True,
        )
        # `run_experiment` returns calibrated validation probabilities; the
        # calibration-half probabilities are put on the same scale by hand.
        members_val[tag] = p_val
        members_calib[tag] = apply_temperature(
            model.predict_proba(dataset, calib_rows), res.temperature)

    # -- count-based member ---------------------------------------------------
    add_single("ngram", NGramModel(sel["ngram_order"], sel["ngram_alpha"]),
               {"order": sel["ngram_order"], "alpha": sel["ngram_alpha"]})

    # -- classical member: all available rows, not the sweep subsample --------
    add_single("gbm", GBMModel(SPECS["full"], max_iter=sel["gbm_max_iter"],
                               learning_rate=sel["gbm_lr"],
                               max_leaf_nodes=sel["gbm_leaves"],
                               max_train_rows=None),
               {"lr": sel["gbm_lr"], "leaves": sel["gbm_leaves"], "rows": "all"})

    # -- deep members, pooled over seeds -------------------------------------
    deep = [("gru", sel["gru"], gru_seeds), ("transformer", sel["transformer"], trf_seeds)]
    if "rotary" in sel:
        deep.append(("rotary", sel["rotary"], rotary_seeds))
    for tag, base_cfg, seeds in deep:
        val_probs, calib_probs, scores = [], [], []
        for s in seeds:
            model = NeuralModel(NeuralConfig(**base_cfg, seed=s))
            res, p_val, _ = run_experiment(
                f"final_{tag}_s{s}", model, dataset, fit, inner, val, seed=s,
                config={"final": True, "arch": tag, "seed": s, **base_cfg},
                return_probs=True,
            )
            scores.append(res.log_loss)
            val_probs.append(p_val)
            calib_probs.append(apply_temperature(
                model.predict_proba(dataset, calib_rows), res.temperature))
        members_val[tag] = pool_log_probs(val_probs)
        members_calib[tag] = pool_log_probs(calib_probs)
        pooled = log_loss(members_val[tag], y)
        print(f"  {tag}: members {np.mean(scores):.4f} +/- {np.std(scores):.4f}"
              f"  ->  {len(seeds)}-seed pool {pooled:.4f}")
        log_result(ExperimentResult(
            name=f"final_pool_{tag}", model="SeedPool", fold=0, seed=0,
            n_eval=len(val_rows), log_loss_raw=round(pooled, 5),
            log_loss=round(pooled, 5), temperature=1.0,
            accuracy=round(accuracy(members_val[tag], y), 5),
            top3_accuracy=round(top_k_accuracy(members_val[tag], y, 3), 5),
            ece=round(expected_calibration_error(members_val[tag], y), 5),
            fit_seconds=0.0,
            config=json.dumps({"seeds": list(seeds), "member_mean": round(float(np.mean(scores)), 5),
                               "member_std": round(float(np.std(scores)), 5)}, sort_keys=True),
        ))

    # -- blend ----------------------------------------------------------------
    names = list(members_val)
    ens = LogProbEnsemble(names).fit([members_calib[n] for n in names], y_calib)
    p_ens = ens.predict_proba([members_val[n] for n in names])
    score = log_loss(p_ens, y)
    lo, hi = bootstrap_ci(p_ens, y, dataset.seq_index[val_rows], n_boot=400)
    print(f"\n  {'FINAL blend':46s} log loss {score:.4f}  [95% CI {lo:.4f}, {hi:.4f}]")
    print(f"  weights {ens.report()}")

    # -- what each member is worth -------------------------------------------
    print("\n  leave-one-member-out:")
    drops = {}
    for drop in names:
        keep = [n for n in names if n != drop]
        sub = LogProbEnsemble(keep).fit([members_calib[n] for n in keep], y_calib)
        s_sub = log_loss(sub.predict_proba([members_val[n] for n in keep]), y)
        drops[drop] = round(s_sub - score, 5)
        print(f"    without {drop:14s} {s_sub:.4f}   ({s_sub - score:+.4f})")

    log_result(ExperimentResult(
        name="final_blend", model="LogProbEnsemble", fold=0, seed=0,
        n_eval=len(val_rows), log_loss_raw=round(score, 5), log_loss=round(score, 5),
        temperature=1.0,
        accuracy=round(accuracy(p_ens, y), 5),
        top3_accuracy=round(top_k_accuracy(p_ens, y, 3), 5),
        ece=round(expected_calibration_error(p_ens, y), 5),
        fit_seconds=0.0,
        config=json.dumps({"weights": ens.report(), "ci95": [round(lo, 5), round(hi, 5)],
                           "leave_one_out": drops,
                           "gru_seeds": list(gru_seeds), "trf_seeds": list(trf_seeds),
                           "rotary_seeds": list(rotary_seeds) if "rotary" in sel else []},
                          sort_keys=True),
    ))

    sel["final"] = {"gru_seeds": list(gru_seeds), "trf_seeds": list(trf_seeds),
                    "gbm_rows": "all", "weights": ens.report()}
    if "rotary" in sel:
        sel["final"]["rotary_seeds"] = list(rotary_seeds)
    (C.RESULTS_CSV.parent / "selected_config.json").write_text(json.dumps(sel, indent=2))
    print("\n  wrote the member recipe into experiments/selected_config.json")



def stage_noise(dataset, states=(2210, 7, 1234, 99)) -> None:
    """How large a difference in the tabular model is worth reading at all.

    The deep models get their error bars from the `seeds` stage. The boosting
    model is deterministic given its data, but it is fitted on a random
    subsample of the rows, and the random state also picks the rows its
    histogram bins are computed from, so it has a run-to-run spread too, and
    every feature ablation is read against it. A
    feature group whose effect is smaller than this spread has not been shown
    to do anything.
    """
    fit, inner, val = _split(dataset)
    print(f"\n[noise] the same tabular configuration, {len(states)} random states")
    scores = []
    for st in states:
        res = run_experiment(
            "noise_gbm",
            GBMModel(SPECS["full"], max_iter=500, learning_rate=0.06,
                     max_train_rows=GBM_SAMPLE, random_state=st),
            dataset, fit, inner, val, seed=st,
            config={"random_state": st, "spec": "full"},
        )
        scores.append(res.log_loss)
    spread = float(np.std(scores))
    print(f"  tabular model: {np.mean(scores):.4f} +/- {spread:.4f}  "
          f"(range {min(scores):.4f}-{max(scores):.4f})")
    print(f"  -> differences below about {2 * spread:.4f} are not interpretable")


def main() -> None:
    ap = argparse.ArgumentParser(description="EventFlow experiment stages")
    ap.add_argument("--stage", required=True,
                    choices=["baselines", "models", "tune", "tune_rotary", "ablations",
                             "cv", "seeds", "select", "final", "noise", "summary"])
    args = ap.parse_args()

    if args.stage == "summary":
        print(summarise().to_string())
        return
    if args.stage == "select":
        stage_select()
        return

    dataset = D.load_train()
    print(f"loaded {dataset.n_rows:,} rows / {dataset.n_seq:,} sequences")
    {
        "baselines": stage_baselines,
        "models": stage_models,
        "tune": stage_tune,
        "tune_rotary": stage_tune_rotary,
        "ablations": stage_ablations,
        "cv": stage_cv,
        "seeds": stage_seeds,
        "final": stage_final,
        "noise": stage_noise,
    }[args.stage](dataset)


if __name__ == "__main__":
    main()
