<div align="center">

# EventFlow

### Predicting the next event in a system's history

Given the events a system has produced so far, output a probability for each of the
14 event types that could come next. Scored by multiclass **log loss** (lower is better).

**Team ZAI** · AI2210 Deep Learning & Neural Networks · Group Project

![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white)
![Metric](https://img.shields.io/badge/metric-log%20loss-2a78d6)
![Tests](https://img.shields.io/badge/tests-pytest-1baf7a)

[Results](#results) ·
[Results in pictures](docs/RESULTS.md) ·
[Where to find what](#where-to-find-what) ·
[Quick start](#quick-start) ·
[How it works](#how-it-works) ·
[Reproduce](#reproducing-the-results) ·
[Report (PDF)](reports/report_mbzuai.pdf) ·
[Slides (PDF)](reports/slides_mbzuai.pdf) ·
[Contributors](#contributors)

</div>

---

## Results

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/model_comparison_dark.png">
  <img src="docs/img/model_comparison_light.png" alt="Validation log loss of every model, from the class prior (2.165) down to the submitted blend (1.421)" width="820">
</picture>
</div>

<table align="center">
<tr>
<td align="center"><b>1.421</b><br><sub>log loss<br>held-out split</sub></td>
<td align="center"><b>1.440</b><br><sub>log loss<br>provided test set, scored once</sub></td>
<td align="center"><b>1.432 ± 0.003</b><br><sub>log loss<br>5-fold cross-validation</sub></td>
<td align="center"><b>53.9%</b><br><sub>top-1 accuracy<br>14 classes</sub></td>
<td align="center"><b>80.2%</b><br><sub>top-3 accuracy</sub></td>
<td align="center"><b>1.726</b><br><sub>log loss of the<br>provided template</sub></td>
</tr>
</table>

| Model | What it sees | Log loss |
|---|---|---:|
| Uniform | nothing | 2.639 |
| Class prior | class frequencies | 2.165 |
| Provided template (logistic regression) | the current row and its sensors | 1.726 |
| Smoothed n-gram, order 5 | the last 5 events | 1.630 |
| Transformer, learned positions, one seed | the whole history, attention | 1.504 |
| Gradient-boosted trees | hand-built summaries of the history | 1.476 |
| GRU, one seed | the whole history, recurrent state | 1.456 |
| GRU, 5 seeds pooled | geometric mean of 5 runs | 1.440 |
| Transformer, rotary positions, one seed | the whole history, attention by distance | 1.434 |
| Transformer, rotary positions, 5 seeds pooled | geometric mean of 5 runs | 1.422 |
| **Submitted blend** | rotary pool 0.77 + GRU pool 0.17 + trees 0.07 | **1.421** |

The 95% bootstrap interval of the submitted blend is [1.412, 1.431], resampling whole
sequences.

### On the provided test set

The test set was scored once, after the model was frozen. It asks for one prediction for
each of 900 sequences.

| Model | Held-out split | Test set | Test top-1 | Test top-3 |
|---|---:|---:|---:|---:|
| Smoothed n-gram, order 5 | 1.630 | 1.653 | 50.7% | 73.0% |
| Transformer, learned positions, 3 seeds pooled | 1.489 | 1.497 | 53.9% | 77.4% |
| Gradient-boosted trees | 1.476 | 1.475 | 56.4% | 79.1% |
| GRU, 5 seeds pooled | 1.440 | 1.460 | 54.9% | 79.1% |
| Transformer, rotary positions, 5 seeds pooled | 1.422 | 1.441 | 55.0% | 80.1% |
| **Submitted blend** | **1.421** | **1.440** | **55.8%** | **80.2%** |

The 95% bootstrap interval of the test score is [1.357, 1.519]. It is much wider than the
held-out one because it rests on 900 predictions, not 122,705, and it contains the held-out
estimate. The models finish in the same order by log loss on both.

> [!IMPORTANT]
> **Two findings carry the result.**
> 1. **How the Transformer is told about order.** With learned absolute positions it is
>    the weakest learned model. With rotary positions, where attention depends on how far
>    apart two events are, the same network is the strongest (−0.074 at a fixed size and
>    seed). A control run isolates the change: see `scripts/course_architectures.py`.
> 2. **Pooling seeds beats mixing architectures.** Five seeds of one model pooled are
>    worth 0.012 to 0.018; blending different single-seed models is worth 0.006. So each
>    architecture enters the blend as one pooled member.

> [!NOTE]
> **The event sequence carries almost all of the signal.** The dataset ships sixteen
> sensor channels. On top of the event history, the eleven informative ones improve the
> tree model by 0.007, which is above its noise floor (0.0016) but a ninth of what
> summarising the history is worth. Five columns already shown to be noise add nothing
> further (0.0004). The sensors were tested in the tree model only and are not in the
> submitted model.

### The result in two pictures

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/position_encoding_dark.png">
  <img src="docs/img/position_encoding_light.png" alt="Architecture comparison: the Transformer with learned positions scores 1.5171, with rotary positions 1.4430" width="820">
</picture>
</div>

Only the position encoding differs between the first row and the rotary rows. The control
row shows the gain does not come from rewriting the attention code.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/cv_folds_dark.png">
  <img src="docs/img/cv_folds_light.png" alt="Log loss of each model in each of five cross-validation folds, with the mean" width="820">
</picture>
</div>

The ranking is the same in every one of five folds.

**More charts, each with a short explanation: [docs/RESULTS.md](docs/RESULTS.md).**

---

## Where to find what

| I want to… | Go to |
|---|---|
| read the full write-up | [`reports/report_mbzuai.pdf`](reports/report_mbzuai.pdf) |
| see the presentation | [`reports/slides_mbzuai.pdf`](reports/slides_mbzuai.pdf) |
| see the presentation with less text on each slide | [`reports/slides_mbzuai_lean.pdf`](reports/slides_mbzuai_lean.pdf) |
| see every result as a chart | [`docs/RESULTS.md`](docs/RESULTS.md) |
| look at the data analysis | [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) |
| compare the models | [`notebooks/02_models.ipynb`](notebooks/02_models.ipynb) |
| see the controlled experiments | [`notebooks/03_ablations.ipynb`](notebooks/03_ablations.ipynb) |
| see the generated sequences | [`notebooks/04_generation.ipynb`](notebooks/04_generation.ipynb) |
| read the model code | [`eventflow/models/`](eventflow/models) |
| see how a run is fitted, calibrated and scored | [`eventflow/experiment.py`](eventflow/experiment.py) |
| see every experiment stage | [`eventflow/run.py`](eventflow/run.py) |
| trace a number in the report to a run | [`experiments/results.csv`](experiments/results.csv) |
| know what each results file is | [`experiments/README.md`](experiments/README.md) |
| check for leakage | [`tests/test_pipeline.py`](tests/test_pipeline.py) |
| see the plan the project started from | [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) |

### Repository map

```text
EventFlow-deep-learning-project/
│
├── eventflow/                 the Python package: everything that produces a number
│   ├── config.py              paths, class order, column groups, protocol constants
│   ├── data.py                loading, sequence structure, splits, evaluation masks
│   ├── features.py            causal feature table for the tree model
│   ├── evaluate.py            log loss, temperature scaling, calibration metrics
│   ├── experiment.py          fit, calibrate, score and log one run
│   ├── run.py                 experiment stages: baselines, tuning, ablations, CV, final
│   ├── analysis.py            error analysis and its figures
│   ├── generate.py            sequence rollouts and their diagnostics
│   ├── final_test.py          the single evaluation on the provided test set
│   └── models/
│       ├── ngram.py           count-based reference
│       ├── gbm.py             gradient-boosted trees
│       ├── neural.py          GRU, LSTM, Transformer (learned or rotary), convolutions
│       └── ensemble.py        seed pooling and the weighted blend
│
├── scripts/                   one-off studies and build helpers
│   ├── run_all.sh             every stage, end to end
│   ├── build_report.sh        regenerate tables, compile the PDFs (both designs)
│   ├── run_notebooks.sh       execute the notebooks in place
│   ├── make_report_tables.py  every table in the report, from experiments/results.csv
│   ├── make_readme_figure.py  the chart at the top of this page
│   ├── make_result_figures.py the charts in docs/RESULTS.md
│   ├── make_report_figures.py the charts and diagrams in the report and slides
│   ├── protocol_effect.py     what the evaluation protocol is worth
│   ├── check_lstm_backend.py  an LSTM result that belonged to the accelerator
│   ├── relog_lstm_cpu.py      the corrected LSTM row
│   ├── course_architectures.py  convolutions, and rotary positions for the Transformer
│   ├── feature_audit.py       six further feature groups against the noise floor
│   ├── push_accuracy.py       larger recurrent models, a local cache, seed pooling
│   └── data_ceiling.py        how predictable the next event is at all
│
├── experiments/               what the runs produced (see experiments/README.md)
│   ├── results.csv            one row per run: the source of every reported number
│   ├── selected_config.json   the frozen configuration of the submitted model
│   └── logs/                  console output of each stage
│
├── notebooks/                 01 data, 02 models, 03 ablations, 04 generation
├── reports/                   report and slides (LaTeX, PDFs, tables, figures)
├── tests/                     leakage and correctness tests
├── docs/                      results gallery (RESULTS.md), charts, the initial plan
├── requirements.txt           pinned dependencies
└── data/                      the assignment's CSV files (not committed)
```

---

## Quick start

Requires Python 3.11.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Put the three files distributed with the assignment in `data/`:

```text
data/eventflow_train.csv
data/eventflow_test.csv
data/eventflow_test_labels.csv
```

They are not committed (`eventflow_train.csv` is 419 MB). On first load the training CSV
is converted to a parquet cache under `data/cache/`, which makes every later run about
twenty times faster.

Check that the pipeline is sound:

```bash
PYTHONPATH=. python3 -m pytest tests -q
```

---

## How it works

```mermaid
flowchart LR
    A[("Training CSV<br/>6,500 histories<br/>1.2M events")] --> B["Split by sequence<br/>fit / inner / val"]
    B --> C1["Event tokens,<br/>gaps, severity"]
    B --> C2["Causal feature table"]
    C1 --> M1["GRU / LSTM"]
    C1 --> M2["Transformer<br/>learned positions"]
    C1 --> M3["Transformer<br/>rotary positions"]
    C2 --> M4["Gradient-boosted<br/>trees"]
    B --> M5["Smoothed n-gram"]
    M1 --> P["Pool seeds,<br/>calibrate"]
    M2 --> P
    M3 --> P
    M4 --> E["Weighted blend"]
    M5 --> E
    P --> E
    E --> R1["Validation and<br/>5-fold CV"]
    E --> R2["Test set,<br/>scored once"]
    M1 --> G["Sequence generation<br/>and diagnostics"]

    classDef data fill:#e8f1fc,stroke:#2a78d6,color:#0b0b0b
    classDef model fill:#fdeee7,stroke:#eb6834,color:#0b0b0b
    classDef blend fill:#e4f6ef,stroke:#1baf7a,color:#0b0b0b
    classDef out fill:#efecfb,stroke:#6250d6,color:#0b0b0b
    class A,B,C1,C2 data
    class M1,M2,M3,M4,M5 model
    class P,E blend
    class R1,R2,G out
```

### The models

| Model | Kind | How it uses the history |
|---|---|---|
| Smoothed n-gram | count-based reference | counts over the last *k* events with Dirichlet backoff; saturates at order 4–5 |
| Gradient-boosted trees | classical | only through features we designed: the last 16 events, cumulative and decayed class counts, time since each class, run length, gap statistics, position, severity |
| GRU / LSTM | deep | compresses the whole history into a recurrent state |
| Transformer | deep | attends over the whole history; run with learned absolute positions and with rotary positions |
| Dilated causal convolutions | deep | a fixed window that doubles with every block; used in the architecture ablation only |

All parameters are trained from scratch on the training data. There are no pretrained
weights, embeddings or external models anywhere in the repository.

### Validation protocol

This is what makes the comparisons meaningful.

1. **Split by sequence, never by row.** A system's history is entirely on one side of the
   split.
2. **Score only the positions the test set asks about.** Test histories are 90–250 events
   long, so validation scores predictions at index ≥ 90 (`MIN_EVAL_POS` in
   `eventflow/config.py`). Scoring every position, as the provided template does, gives
   numbers that are not comparable to the test score.
3. **Fit nothing on the reported split.** `fit` trains the model. `inner` is held back and
   halved: one half for early stopping, the other for the calibration temperature and the
   blend weights. `val` produces the reported number. The hyperparameter sweeps do compare
   their candidates on `val`, so a selected configuration's score there is slightly
   optimistic: under cross-validation each one is 0.002 to 0.009 worse. The test set is
   the clean estimate.
4. **Five-fold cross-validation** for the final comparison, with the same protocol inside
   each fold.
5. **Everything fitted is fitted inside the fold**: counts, class priors, gap quantiles,
   normalisation, early stopping, temperature, blend weights.

<details>
<summary><b>Why early stopping is at sequence level, and what the tests enforce</b></summary>

<br>

scikit-learn's `validation_fraction` splits rows, and consecutive rows of one sequence
differ only by a one-step shift of the lag features, so its internal validation rows are
near-duplicates of its training rows. The tree model is therefore given an explicit,
sequence-disjoint validation set.

Splitting `inner` in half matters too: fitting the temperature on the same rows that chose
the stopping epoch makes a model look better calibrated than it is, and would tilt the
blend towards the deep members.

The tests check these points:

- `test_features_are_causal` rewrites the second half of every sequence (events,
  severity, timestamps and all sixteen sensors) and asserts that every earlier row's
  features are unchanged.
- `test_sequence_networks_do_not_look_ahead` does the same for every network.
- `test_no_sequence_sees_an_earlier_sequence` randomises the first three sequences and
  checks every row of the later ones.
- `tests/test_neural.py` guards a prediction cache and batched generation.
- `tests/test_generation.py` checks that the order-sensitive diagnostics respond to
  ordering and not only to event frequency.

</details>

<details>
<summary><b>What the data turned out to be</b></summary>

<br>

The exploratory analysis in `notebooks/01_eda.ipynb` drives the feature design:

- `subsystem` is a deterministic function of `event_type` and carries no extra
  information.
- `device_family` and `firmware_channel` are constant within a sequence; `shift_code` and
  `operator_group` are sticky random walks. All four have mutual information below
  0.002 nats with the next event.
- `telemetry_ch_1..4` and `ambient_index` are decoys (mutual information 0.0001–0.0012,
  |r| ≤ 0.12 with every other column).
- Four sensor pairs are strongly redundant (|r| = 0.60–0.80).
- For every informative sensor, mutual information with the *current* event is larger
  than with the *next* one: the sensors largely re-encode what is already known.
- Missing values are missing completely at random (about 1.5% per column).

Sensors are therefore off by default in `FeatureSpec` and kept as an ablation arm. That
ablation found them worth 0.007 to the tree model, and the decoys worth nothing on top.

</details>

---

## Reproducing the results

Everything, end to end (several hours on a laptop):

```bash
bash scripts/run_all.sh
```

Each stage writes a log to `experiments/logs/` and appends its runs to
`experiments/results.csv`. Stages can also be run one at a time:

| Stage | Command | What it does |
|---|---|---|
| baselines | `python3 -m eventflow.run --stage baselines` | trivial and count-based references |
| models | `python3 -m eventflow.run --stage models` | the main approaches, one run each |
| tune | `python3 -m eventflow.run --stage tune` | hyperparameter sweeps |
| select | `python3 -m eventflow.run --stage select` | freeze the chosen configuration (run `final` again after it) |
| noise | `python3 -m eventflow.run --stage noise` | measure the noise floor |
| ablations | `python3 -m eventflow.run --stage ablations` | one-factor-at-a-time studies |
| seeds | `python3 -m eventflow.run --stage seeds` | seed-to-seed spread |
| cv | `python3 -m eventflow.run --stage cv` | 5-fold cross-validation and the ensemble |
| final | `python3 -m eventflow.run --stage final` | fit and score the submitted model |
| summary | `python3 -m eventflow.run --stage summary` | aggregate the results log |
| error analysis | `python3 -m eventflow.analysis` | error tables and figures |
| generation | `python3 -m eventflow.generate` | rollouts and their diagnostics |

Prefix each command with `PYTHONPATH=.` when running from the repository root. The stages
depend on each other in the order shown: `select` reads the rows `tune` logged, and `cv`
and `final` read the configuration `select` froze.

> [!TIP]
> Run `--stage noise` before reading any ablation. It refits one configuration under
> several random states and prints the size of difference that is not interpretable:
> about 0.0016 for the tree model and 0.006 for the deep models.

The report and slides are rebuilt from the logged numbers, so no table in them is typed by
hand:

```bash
bash scripts/build_report.sh
```

```bash
bash scripts/run_notebooks.sh
```

`build_report.sh` needs `tectonic` to compile the PDFs.

The submitted report and slides are `report_mbzuai.pdf` and `slides_mbzuai.pdf`, set in
the navy, sand and cream of the university's website by `report_mbzuai.tex` and
`slides_mbzuai.tex`. `report.tex` and `slides.tex` set the same content in a plainer
design; the script builds those PDFs too, but they are not committed. The words are in
`report_body.tex` and `slides_body.tex`, so the two designs cannot drift apart, and
`scripts/make_report_figures.py` draws the figures once for each.

`slides_mbzuai_lean.tex` is a shorter cut of the deck: the same slides, figures and
tables with only the text a listener needs on screen. Its frames are in
`slides_body_lean.tex`.

The sources are cited in the report and listed at its end; the reference list does not
count towards the page limit. Every deck closes with a slide of the main ones
(`slides_sources.tex`).

### The test set is evaluated once

`run_all.sh` does not touch the test set. Scoring it a second time, after seeing the first
result, would let it influence the final model. Run it by hand, once, when the model is
frozen:

```bash
PYTHONPATH=. python3 -m eventflow.final_test
```

It reads `experiments/selected_config.json`, so the model scored on the test set is the
one the validation experiments chose, and it refuses to overwrite an existing
`experiments/final_test_results.json`.

This has been done: the result is in `experiments/final_test_results.json`, its log in
`experiments/logs/final_test.log` and its bootstrap interval in
`experiments/final_test_interval.json`. Because that result file is committed, the
command above stops with a message in this repository. That is deliberate. To reproduce
the evaluation from the raw files, refit and score again with

```bash
PYTHONPATH=. python3 -m eventflow.final_test --force
```

which overwrites the result file and saves the predicted probabilities to
`artifacts/test_probabilities.npy` (`artifacts/` is not committed). The interval is then
recomputed from those saved predictions, without refitting anything, by
`python3 -m eventflow.final_test --interval`.

The same code path can be rehearsed first, as often as needed, on a pseudo test set carved
out of the training file. The rehearsal never reads the provided test files:

```bash
PYTHONPATH=. python3 -m eventflow.final_test --dry-run
```

<details>
<summary><b>Hardware and the experiment log</b></summary>

<br>

The deep models train on Apple Silicon (MPS), CUDA or CPU, selected automatically. One
epoch over all 6,500 sequences takes roughly 8 s (Transformer) or 16 s (GRU) on an M4 Max;
no cluster is needed.

`experiments/results.csv` has one row per run:

| Column | Meaning |
|---|---|
| `name` | experiment identifier, for example `A1_trf_ctx8` |
| `model`, `fold`, `seed` | what was run, where, with which seed |
| `log_loss` | the headline number, after temperature calibration |
| `log_loss_raw` | before calibration |
| `temperature` | calibration temperature fitted on the inner split |
| `accuracy`, `top3_accuracy`, `ece` | secondary metrics |
| `fit_seconds`, `config`, `timestamp` | cost and exact configuration |
| `device`, `code_version` | hardware and git revision that produced the row |

Log losses are not bit-identical across hardware backends, so a result is reproducible
together with its `device`. `device` is the accelerator of the session that produced the
row; the count-based and tree models always run on the CPU. The experiments were run
before the repository's first commit, so every row carries `nogit-dirty` in
`code_version`; a row is tied to its code by `name` and `config`, not by a revision.

</details>

---

## Contributors

**Team ZAI**

- Ahmed Waqqas Alawlaqi
- Ali Saif Almehrzi
- Insar Tungushbayev
- Zayed Abdulhadi Amer Abdulhadi AlAhbabi
- Ali Humaid Sulaiman Yaarobi
