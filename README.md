# EventFlow — Temporal Event Prediction

AI2210 group project. Given the observed history of a system, predict a probability
distribution over the **next event** (14 classes). Scored by multiclass **log loss**,
lower is better.

---

## Headline result

| Model | Information used | Validation log loss |
|---|---|---|
| Uniform | — | 2.639 |
| Class prior | class frequencies | 2.166 |
| Provided template (logistic regression, current row) | current event + sensors | 1.726 |
| Smoothed n-gram, order 4 | last 4 events | 1.630 |
| Causal Transformer, learned positions | full prefix, attention | 1.517 |
| Gradient-boosted trees | engineered causal history features | 1.477 |
| Recurrent model (GRU), single seed | full prefix, recurrent state | 1.456 |
| Recurrent model (GRU), 5 seeds pooled | as above, geometric mean of 5 runs | 1.440 |
| Causal Transformer, rotary positions, single seed | full prefix, attention by distance | 1.434 |
| Causal Transformer, rotary positions, 5 seeds pooled | as above, geometric mean of 5 runs | 1.422 |
| **Submitted blend** | rotary pool (0.77) + GRU pool (0.17) + trees (0.07) | **1.421** |

The submitted blend's 95% sequence-level bootstrap interval is [1.412, 1.431], with top-1
accuracy 0.539 and top-3 accuracy 0.802. Two things carry the result. Replacing the
Transformer's learned absolute positions with rotary ones moves it from the weakest
learned model to the strongest (−0.074 at a fixed size and seed; the control is in
`scripts/course_architectures.py`). And pooling five seeds of one architecture
(−0.012 to −0.015) is worth more than blending different single-seed architectures
(−0.006), so each architecture enters the blend as one pooled member.

All validation numbers use the protocol in [Validation protocol](#validation-protocol).
The authoritative, reproducible numbers are in `experiments/results.csv`; the report
cites that file.

---

## Setup

Requires Python 3.11.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place the three files distributed with the assignment in `data/`:

```
data/eventflow_train.csv
data/eventflow_test.csv
data/eventflow_test_labels.csv
```

They are deliberately not committed (`eventflow_train.csv` is 419 MB). On first load the
training CSV is converted to a parquet cache under `data/cache/`, which makes every later
run about twenty times faster.

---

## Reproducing the results

Everything, end to end:

```bash
bash scripts/run_all.sh
```

That runs the stages below in order and writes a log per stage to `experiments/logs/`.
Expect several hours on a laptop. Individual stages can be run on their own:

```bash
PYTHONPATH=. python3 -m eventflow.run --stage baselines   # trivial + count-based references
PYTHONPATH=. python3 -m eventflow.run --stage models      # the three main approaches
PYTHONPATH=. python3 -m eventflow.run --stage tune        # hyperparameter sweeps
PYTHONPATH=. python3 -m eventflow.run --stage select      # freeze the chosen configuration
PYTHONPATH=. python3 -m eventflow.run --stage noise       # measure the noise floor
PYTHONPATH=. python3 -m eventflow.run --stage ablations   # one-factor-at-a-time studies
PYTHONPATH=. python3 -m eventflow.run --stage seeds       # seed variance
PYTHONPATH=. python3 -m eventflow.run --stage cv          # 5-fold CV + ensemble
PYTHONPATH=. python3 -m eventflow.run --stage final       # fit and score the submitted model
PYTHONPATH=. python3 -m eventflow.run --stage summary     # aggregate experiments/results.csv

PYTHONPATH=. python3 -m eventflow.analysis                # error analysis + report figures
PYTHONPATH=. python3 -m eventflow.generate                # generative rollouts + diagnostics
```

Run `--stage noise` before reading any ablation: it refits one configuration under
several random states and prints the size of difference that is *not* interpretable.
Every delta in the report is quoted against it.

The report and slides are rebuilt from the logged numbers — no figure in them is typed
by hand:

```bash
bash scripts/build_report.sh    # regenerate tables, compile both PDFs (needs tectonic)
bash scripts/run_notebooks.sh   # execute the four notebooks in place
```

### The test set is evaluated once

`run_all.sh` deliberately does **not** touch the test set. Scoring it a second time, after
seeing the first result, would let it influence the final model. Run it by hand, once,
when the model is frozen:

```bash
PYTHONPATH=. python3 -m eventflow.final_test
```

It reads `experiments/selected_config.json` -- written by the `select` and `final`
stages -- so the model reported on the test set is exactly the one the validation
experiments chose, and it refuses to overwrite an existing
`experiments/final_test_results.json`.

Because that run happens exactly once, the same code path can be rehearsed first on a
pseudo test set carved out of the training file. The rehearsal may be repeated freely and
never reads the provided test files:

```bash
PYTHONPATH=. python3 -m eventflow.final_test --dry-run
```

Tests, including the leakage checks:

```bash
PYTHONPATH=. python3 -m pytest tests -q
```

Hardware: the deep models train on Apple Silicon (MPS), CUDA, or CPU — selected
automatically. One epoch over all 6,500 sequences takes roughly 8 s (Transformer) or
16 s (GRU) on an M4 Max; no cluster is needed.

---

## Validation protocol

This is the part that makes every comparison in the report meaningful.

1. **Split by sequence, never by row.** A system's history appears in exactly one of the
   fitting and scoring halves, so local context cannot leak across the split.
2. **Score only the positions the test set asks about.** Test prefixes are 90–250 events
   long, so validation scores only predictions of events at index ≥ 90
   (`MIN_EVAL_POS` in `eventflow/config.py`). Scoring every position instead — as the
   provided template does — mixes in much harder early positions and produces numbers
   that are not comparable to the test score.
3. **Four-way split.** `fit` trains the model; `inner` is held back and then split in
   half, one half for early stopping and the other for the calibration temperature and
   the ensemble weights; `val` produces the reported number. Splitting `inner` matters:
   fitting the temperature on the same rows that chose the stopping epoch makes a model
   look better calibrated than it is, and would tilt the ensemble weights towards the
   deep members, whose predictions on those rows are not genuinely out of sample.
4. **Five-fold cross-validation** (`--stage cv`) for the final model comparison, with the
   same protocol inside each fold.
5. **Everything fitted is fitted inside the fold**: n-gram counts, class priors, gap
   quantile edges, log-gap normalisation, early stopping, calibration temperature,
   ensemble weights.
6. **Early stopping is also at sequence level.** scikit-learn's `validation_fraction`
   splits rows, and consecutive rows of one sequence differ only by a one-step shift of
   the lag features, so its internal validation rows are near-duplicates of its training
   rows. The gradient-boosting model is therefore given an explicit, sequence-disjoint
   validation set through `X_val`/`y_val`.

`tests/test_pipeline.py` enforces these points. `test_features_are_causal` corrupts the
second half of **every** sequence -- events, severity, timestamps and all sixteen sensors
-- and asserts that every earlier row's features are bit-identical;
`test_no_sequence_sees_an_earlier_sequence` randomises the first three sequences entirely
and checks every row of later ones. `tests/test_neural.py` guards two bugs that would
otherwise fail silently: a prediction cache that must be keyed on the dataset rather than
its size, and batched generation that must not let one prefix change another's
continuation. `tests/test_generation.py` verifies that the order-sensitive diagnostics
really do respond to ordering and not just to event frequency.

---

## Repository layout

```
eventflow/
  config.py        paths, class order, column groups, protocol constants
  data.py          loading, sequence structure, splits, evaluation masks
  features.py      causal feature construction (FeatureSpec switches each group)
  evaluate.py      log loss, temperature scaling, calibration and error metrics
  experiment.py    uniform fit/calibrate/score/record harness
  run.py           experiment stages (baselines, models, tune, ablations, cv)
  analysis.py      error analysis and report figures
  generate.py      autoregressive rollouts and the five generative diagnostics
  final_test.py    the single evaluation on the provided test set
  models/
    ngram.py       hierarchical smoothed backoff n-gram (count-based reference)
    gbm.py         gradient-boosted trees on engineered features (classical)
    neural.py      GRU / LSTM / causal Transformer / dilated convolutions (deep), plus generation
    ensemble.py    weighted log-probability blend
experiments/
  results.csv                 every run: name, fold, seed, metrics, config
  logs/                       stage logs
  generation_diagnostics.csv  generative analysis table
  error_*.csv                 error-analysis tables
notebooks/      01_eda, 02_models, 03_ablations, 04_generation
reports/        report sources and figures
scripts/
  run_all.sh            every experiment stage, end to end
  build_report.sh       regenerate report tables and compile both PDFs
  run_notebooks.sh      execute the notebooks in place
  make_report_tables.py every table in the report, built from experiments/results.csv
  protocol_effect.py    what the evaluation protocol is worth, in nats
  check_lstm_backend.py MPS vs CPU for the LSTM (an accelerator artefact we hit)
  relog_lstm_cpu.py     the corrected LSTM architecture row
  course_architectures.py  convolutions, and rotary positions for the Transformer
  data_ceiling.py       how predictable the next event is at all (Fano bound, matched-row controls)
  feature_audit.py      six candidate feature groups against the measured noise floor
  push_accuracy.py      larger recurrent models, a sequence-local cache, seed pooling
tests/          pipeline and leakage tests
```

---

## Modelling approaches

Three genuinely different approaches, as required, plus a count-based reference and an
ensemble:

- **n-gram with hierarchical Dirichlet backoff** — the count-based floor. No learned
  parameters beyond the counts. Saturates at order 4–5.
- **Gradient-boosted trees** (classical) — sees the history only through features we
  designed: the last 16 events, cumulative class frequencies, exponentially-decayed class
  counts at two half-lives, events and time since each class last occurred, run length,
  gap statistics, position and severity.
- **GRU / LSTM** (deep) — compresses the whole prefix into a recurrent state and learns
  its own summaries from raw event tokens.
- **Causal Transformer** (deep) — attends over the whole prefix instead of compressing it.
  Run with learned absolute positions and with rotary positions; the second is the
  strongest single model and carries most of the submitted blend.
- **Dilated causal convolutions** (deep) — a third way to summarise the prefix, used in the
  architecture ablation only.

All parameters are trained from scratch on the training data. There are no pretrained
weights, embeddings or external models anywhere in the repository, as required by §8.2 of
the brief.

### What the data turned out to be

The exploratory analysis (`notebooks/01_eda.ipynb`) drives the feature design:

- `subsystem` is a **deterministic function** of `event_type` and carries no extra
  information.
- `device_family` and `firmware_channel` are constant within a sequence; `shift_code` and
  `operator_group` are sticky random walks. All four have mutual information below
  0.002 nats with the next event.
- `telemetry_ch_1..4` and `ambient_index` are **decoys** (MI ≈ 0.0001–0.0012, zero
  correlation with anything else).
- Four sensor pairs are strongly redundant (|r| = 0.60–0.80).
- For every sensor, MI with the *current* event is at least as large as MI with the
  *next* event: the sensors largely re-encode what is already known.
- Missing values are MCAR (~1.5% per column) and carry no signal.

Sensors are therefore **off by default** in `FeatureSpec` and kept only as an ablation
arm. Switching them back on moves validation loss by less than the same model moves
between random states, and adding the five columns identified above as decoys moves it by
the same amount — which is the control that shows the sensor "gain" is noise. Both arms,
and the measured noise floor (`--stage noise`), are in the experiment log.

---

## Experiment log

`experiments/results.csv` has one row per run:

| column | meaning |
|---|---|
| `name` | experiment identifier (e.g. `A1_trf_ctx8`) |
| `model`, `fold`, `seed` | what was run, where, with which seed |
| `log_loss` | headline number, after temperature calibration |
| `log_loss_raw` | before calibration |
| `temperature` | calibration temperature fitted on the inner split |
| `accuracy`, `top3_accuracy`, `ece` | secondary metrics |
| `fit_seconds`, `config`, `timestamp` | cost and exact configuration |
| `device`, `code_version` | hardware and git revision that produced the row |

Log losses are not bit-identical across hardware backends (MPS, CUDA, CPU), so a result
is only reproducible together with its `device`; `code_version` ties each row to the
revision that produced it, so re-running a stage after a change cannot silently blend old
and new runs into one average. Rows produced before the first commit existed carry
`nogit-dirty` in that column; every row from then on carries a real short revision.

Every number quoted in the report can be traced to a row in this file.
