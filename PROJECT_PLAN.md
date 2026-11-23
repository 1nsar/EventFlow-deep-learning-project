# EventFlow — Analysis and Project Plan

**AI2210 Group Project · Deadline 10 December 2026, 23:59 · 3 members**

This document records (1) what the brief requires, (2) what the training data actually
contains, (3) measured baselines that establish how much signal exists, (4) the proposed
approach, and (5) the division of work.

All numbers below were measured on the training file only. The provided test set has not
been opened.

---

## Status: this is the *initial* plan, kept as a record

The plan was written before the experiments ran, and three things in it were later
overturned by those experiments. It is kept in the repository because the changes are
part of the argument, not in spite of them. **Where this document and the report
disagree, the report is correct** — every number in `reports/report.tex` is generated
from `experiments/results.csv` by `scripts/make_report_tables.py`.

What changed, and why:

1. **The protocol changed, so most numbers in §3 are not comparable to the report's.**
   The baselines here score *every* position of a history. The test set only ever asks
   about positions ≥ 90, so the final protocol scores only those (`MIN_EVAL_POS`). The
   same model scores 1.6874 one way and 1.6300 the other — a 0.057 gap, measured in
   `experiments/protocol_effect.json`. That also explains the two class-prior figures
   below: 2.245 over all positions (§3 opening) and 2.166 over the scored region (§3
   table), which are the same quantity under the two protocols.
2. **"Sensors make it worse" was wrong, and the control is what showed it.** Under the
   final protocol, adding the eleven informative sensors *improves* the tabular model by
   0.0068 — but adding five columns already identified here as pure decoys improves it by
   0.0071, and the measured noise floor for that model is ±0.0008 (so ~0.0016 is the
   smallest interpretable difference). Both effects are noise. The defensible claim is
   "nothing measurable on top of event history", in either direction, and it rests on the
   decoy arm rather than on the sign of a single ablation.
3. **The feature-based ceiling in §3 was pessimistic.** The plan's best tabular model
   reached 1.541 under the old protocol; the submitted model reaches 1.4374 under the new
   one. Two decisions found later account for most of that and neither is in this plan:
   pooling several training seeds of one architecture (worth 0.0148, more than blending
   four different single-seed architectures) and computing the training loss at every
   position rather than only the scored ones (worth 0.0159).

One finding in §4 survived intact and became the report's spine: the event sequence is
very nearly a sufficient statistic, and the provided template's single-row view is worth
less than one extra event of history.

---

## 1. What the brief requires

### 1.1 Grading structure

| Component | Weight | Graded on |
|---|---|---|
| Individual oral examination | 40% | Understanding of the **whole** pipeline, ability to justify choices |
| Team presentation | 30% | Clear technical communication, incl. the generative analysis |
| Written report | 20% | 5–8 pages + cover page (team name, student names), PDF |
| Code & reproducibility | 10% | Runs from provided data, no hidden manual steps |

Report internals: Data Understanding & Representation 30%, Model Development & Comparison
30%, Optimization & Experimental Rigor 15%, Results/Ablations/Error Analysis 15%,
Generative Event-Sequence Analysis 10%.

**Implication:** 70% of the grade is presentation and oral. The leaderboard number is a
small part of the mark. What is graded is the *quality of the experimental argument* and
whether each member can defend every part of it. The plan below is built around that.

### 1.2 Hard requirements checklist

- [ ] ≥3 genuinely different modelling approaches: ≥1 shallow/classical, ≥2 deep.
      Hyperparameter variants do **not** count as different approaches.
- [ ] Feature/representation engineering, including an honest account of what did **not** help.
- [ ] Consistent local validation; tuning and model selection driven by it.
- [ ] Controlled experiments isolating one factor at a time + error analysis of the final model.
- [ ] Generative event-sequence analysis: multi-step autoregressive rollouts from held-out
      prefixes, multiple continuations per prefix, sampling (greedy alone is insufficient),
      **≥3 quantitative diagnostics**, **≥1 sensitive to event ordering**. Required in both
      the report and the presentation.
- [ ] Git repo: all code, `README` with reproduction instructions, dependency file,
      experiment log / results table. Teaching team must have access.
- [ ] Report PDF + repo URL submitted by the deadline.

### 1.3 Hard constraints

- **No pretrained models of any kind** (§8.2): no pretrained weights, embeddings, feature
  encoders, transfer learning, adapters, LoRA, or external learned-model APIs. Every
  learnable parameter must be trained from scratch on the project training data.
  Standard libraries and public *implementations* are fine.
- **No external datasets** for training, representation learning or feature construction.
- **Test set is evaluation-only.** Never train on it, never tune on it, never select on it.
- **No future information.** Any step that learns from data (scalers, encoders, n-gram
  counts, class priors, imputation statistics) must be fitted on the training fold only.
- §8.1 requires that any permitted use of assistance tools follows course policy and is
  disclosed where required. Check the syllabus/forum for the exact policy.

---

## 2. What the data actually is

**Shape:** 1,203,963 rows · 6,500 sequences · 26 columns.
**Sequence length:** min 120, median 185, max 250 (test prefixes are 90–250).
**Target:** 14 event classes.

### 2.1 Class distribution

| Event | Share | | Event | Share |
|---|---|---|---|---|
| RECOVERY | 26.5% | | COMPONENT_REPLACED | 5.0% |
| MAINTENANCE_CHECK | 13.7% | | EMERGENCY_STOP | 4.2% |
| TEMP_WARNING | 12.5% | | LOAD_INCREASE | 3.7% |
| VIBRATION_WARNING | 10.8% | | LOAD_DECREASE | 2.3% |
| COOLING_FAULT | 10.2% | | SENSOR_RESET | 1.8% |
| COOLING_ACTIVATED | 5.5% | | PRESSURE_WARNING | 1.5% |
| | | | ROUTINE_CHECK | 1.3% |
| | | | CONTROL_ALERT | 1.0% |

Uniform Log Loss = 2.639 (matches the brief). Marginal-prior Log Loss = 2.245.

### 2.2 Column audit — this is the core data finding

| Column(s) | Verdict | Evidence |
|---|---|---|
| `subsystem` | **Deterministic function of `event_type`** — zero extra information | Each event maps to exactly one subsystem (100% pure crosstab) |
| `device_family`, `firmware_channel` | **Constant per sequence, no predictive effect** | MI with next event = 0.0011 / 0.0001; class mix identical across families |
| `shift_code`, `operator_group` | **Sticky random walk, no signal** | P(same as previous) = 0.854 for both; MI = 0.0005 / 0.00003 |
| `telemetry_ch_1..4` | **Pure decoys** | MI ≈ 0.0001–0.0009; zero correlation with every other column |
| `ambient_index` | **Near-decoy** | MI = 0.0012; never missing (all others ~1.5% missing) |
| `vibration_reading` ↔ `vibration_probe_b` | Redundant pair | r = +0.80 |
| `temperature_reading` ↔ `temp_probe_b` | Redundant pair | r = +0.61 |
| `coolant_flow` ↔ `efficiency_estimate` | Redundant pair | r = +0.61 |
| `load_reading` ↔ `power_draw` | Redundant pair | r = +0.60 |
| `severity` | Real but largely explained by `event_type` | MI with current event 0.542, with next event 0.131 |
| Missing values | **MCAR noise** | ~1.5% per numeric column, 19.5% of rows affected, MI(n_missing, next) = 0.0001 |

Highest-MI sensors with the next event: `coolant_flow` 0.095, `vibration_reading` 0.094,
`vibration_probe_b` 0.088, `temperature_reading` 0.062, `efficiency_estimate` 0.055.
For every sensor, MI with the **current** event is as large as or larger than MI with the
**next** event — i.e. the sensors mostly re-encode the current event, which is already known.

### 2.3 Temporal structure

- Gaps are bounded in [0.05, 7.50], median 0.956, mean 1.182.
- Not Poisson: std of log-gap is 0.805 vs 1.283 expected for an exponential. Closer to a
  truncated lognormal/gamma.
- Fault events have shorter gaps (COOLING_FAULT 1.011, TEMP_WARNING 1.085,
  VIBRATION_WARNING 1.081) than routine ones (ROUTINE_CHECK 1.396) — bursts are real.
- `gap` MI with next event = 0.0118 — small but non-zero.

### 2.4 Sequential structure

- P(next event = current event) = **0.38**. Strong stickiness.
- Self-transitions: RECOVERY→RECOVERY 0.734, COOLING_FAULT→COOLING_FAULT 0.565,
  TEMP_WARNING→TEMP_WARNING 0.380, VIBRATION_WARNING→VIBRATION_WARNING 0.282.
- Run lengths: overall mean 1.607, P(len = 1) = 0.764; RECOVERY mean run 3.69 (max 21),
  COOLING_FAULT 2.29 (max 23).
- Top trigram: RECOVERY→RECOVERY→RECOVERY, 15.1% of all trigrams.
- 2,742 / 2,744 possible trigrams observed; 31,455 / 38,416 4-grams observed.
- `severity` escalates *within* a run: VIBRATION_WARNING mean severity 1.37 → 1.43 → 1.51
  → 1.58 at run positions 1–4. The same holds for TEMP_WARNING. This is a genuine,
  order-dependent signal.
- Per-sequence class mix is strongly overdispersed vs. homogeneous sampling
  (COOLING_FAULT 4.1×, RECOVERY 3.2×, TEMP_WARNING 2.8×). Part of this is produced by the
  sticky chain itself, but conditional use of per-sequence history still pays (§3).

---

## 3. Measured baselines — how much signal is there

**Protocol used for every number below:** sequences split 5,200 train / 1,300 validation by
`sequence_id` (seed 2210). Evaluation = all validation rows predicting an event at index
≥ 90, which matches the test prefix range (90–250). 122,705 evaluation points. All counts,
smoothing and model fitting done on the training sequences only.

| Model | Information used | Val Log Loss |
|---|---|---|
| Uniform | — | 2.639 |
| Marginal prior | class frequencies | 2.166 |
| Smoothed n-gram, order 1 | previous event | 1.773 |
| Smoothed n-gram, order 2 | last 2 events | 1.674 |
| Smoothed n-gram, order 3 | last 3 events | 1.639 |
| Smoothed n-gram, order 4 | last 4 events | 1.629 |
| Smoothed n-gram, order 5 | last 5 events | 1.629 ← discrete Markov saturates |
| GBM, sensors only (no history) | 11 real sensors | 1.980 |
| GBM, last 4 events | e₁…e₄ | 1.628 |
| GBM, last 8 events | e₁…e₈ | 1.602 |
| GBM, last 16 events | e₁…e₁₆ | 1.588 |
| GBM + sequence-level class histogram & decayed counts | + aggregate history | 1.559 |
| GBM + time-since-last-occurrence per class | + recency | 1.545 |
| GBM + gaps, position, severity | + temporal | **1.541** |
| GBM + real sensor readings | + 11 sensors | 1.544 ← **sensors make it worse** |

For reference, the brief quotes ~1.81 (previous-event table) and ~1.75 (template logistic
regression) on the test set.

### 3.1 The four conclusions that drive the plan

1. **The event sequence is nearly a sufficient statistic.** Sensors alone reach only 1.980;
   added on top of event history they *hurt* by +0.003. This is a strong, defensible
   negative result and exactly the kind of thing §4.1 asks us to report.
2. **Discrete Markov saturates at order 4–5 (1.629), but feature-based models keep
   improving to 1.541.** The gain comes from *aggregate* history — class frequencies,
   exponentially-decayed counts, time since each class last occurred — not from more raw
   lags. A sequence model that builds such summaries internally should do at least as well.
3. **Per-sequence adaptation only pays when combined conditionally.** Linearly mixing the
   n-gram with a per-sequence cache distribution gained almost nothing (1.696 → 1.690),
   while letting a GBM combine cache features *with* local context gained 0.069. Worth
   stating explicitly in the report — it is a non-obvious methodological point.
4. **A realistic target is ≈1.50–1.54 on validation.** The GBM above used only 150k training
   rows and shallow trees; full data and tuning will improve it. A well-tuned sequence model
   plus calibration and a small ensemble should land in that range. That is ~0.21–0.25
   better than the quoted template baseline.

---

## 4. What is wrong with the provided template

The template is a correct pipeline but a deliberately weak model. Specific issues to fix
and to discuss in the report:

1. **Discards all history.** It uses only the current row. Given §3, this is the single
   biggest limitation.
2. **Discards `timestamp` entirely.** No gaps, no position, no burst information.
3. **Validation protocol does not match the test task.** It scores *every* row position,
   while the test predicts one event after a prefix of 90–250. Early positions are harder;
   our measurements show the same model scores ~1.70 on all positions but ~1.65 under the
   test-like protocol. Validation must cut prefixes at test-like lengths or the numbers are
   not comparable.
4. **Includes `subsystem` as a feature** — it is a deterministic function of `event_type`,
   so it is pure redundancy.
5. **Single 80/20 split, one seed.** Not enough to support model-selection claims; we will
   use grouped k-fold and report seed variability for the neural models.
6. **No calibration step.** Log Loss rewards calibration directly; temperature scaling
   fitted on validation is a cheap, legitimate gain.

What to keep: the group-wise split by `sequence_id`, the "last observed row per test
sequence" construction, and the final `log_loss(..., labels=model.classes_)` call — the
class-order handling there is correct and easy to get wrong.

---

## 5. Proposed approach

### 5.1 Representation

Event tokens are the primary representation. Per time step the model sees:

- `event_type` (14-way embedding) — the main input
- `severity` (4-way embedding) — carries within-run escalation
- time gap to the previous event, as `log(gap)` plus a bucketed embedding (16 quantile bins)
- normalised position in the sequence

For the classical model only, these engineered history summaries (all strictly causal):

- last k events as categoricals (k = 16)
- cumulative class frequencies over the observed prefix
- exponentially-decayed class counts at two horizons (half-life ≈ 10 and ≈ 35 events)
- time (in events and in timestamp units) since each class last occurred
- current run length and current run's event identity
- gap statistics: last 3 gaps, mean gap so far, ratio of last gap to running mean

Explicitly **excluded**, with measured justification: `subsystem` (redundant),
`device_family`, `firmware_channel`, `shift_code`, `operator_group` (no signal),
`telemetry_ch_1..4`, `ambient_index` (decoys). Sensors are kept **only** as an ablation arm,
because the measured effect of including them is negative.

### 5.2 Models — four approaches, satisfying §4.2

| # | Model | Role | Why it is genuinely different |
|---|---|---|---|
| 0 | Hierarchical smoothed n-gram (order 1–5, Dirichlet backoff) | Reference baseline | Pure count-based, no learned parameters |
| 1 | **Gradient-boosted trees** on engineered causal history features | Required classical/shallow | Non-parametric, feature-driven, no sequence inductive bias |
| 2 | **GRU / LSTM** over the event-token sequence | Deep #1 | Recurrent state, strictly sequential, learns its own summaries |
| 3 | **Causal Transformer** (decoder-only, small) | Deep #2 | Attention over the whole prefix, no recurrence, content-based lookback |
| 4 | *(optional)* Dilated causal CNN / TCN | Deep #3, architecture ablation | Fixed receptive field, convolutional |
| 5 | Ensemble: weighted log-probability blend of 1–3 | Final submission model | Weights fitted on validation |

Training the neural models: next-event prediction at **every** position of every training
sequence (teacher forcing), cross-entropy loss. 1.2M tokens over 6,500 sequences is small —
a 4-layer, d=128 Transformer or a 2-layer, 256-unit GRU trains in minutes on this machine.
No pretrained components anywhere.

Notes on specifics:
- Weight the loss toward positions ≥ 90 (or evaluate both) so training matches the test regime.
- Avoid label smoothing — it inflates Log Loss directly. Use dropout and early stopping
  instead, then **temperature scaling fitted on the validation fold** for calibration.
- Report mean ± std over ≥3 seeds for every neural result.

### 5.3 Validation protocol (fix this first; everything depends on it)

1. Split by `sequence_id`, never by row. 5-fold `GroupKFold` with a fixed seed.
2. Evaluation = predict the event at index t for all validation rows with t ≥ 90.
   Also report the exactly-test-like variant (one random cut per sequence) to show the
   conclusion is not an artefact of the protocol.
3. Everything learnable — n-gram counts, class priors, imputation medians, scalers,
   encoders, calibration temperature — is fitted inside the fold.
4. Single shared `make_folds()` function used by every model, so comparisons are fair.
5. Refit on all training sequences with the selected hyperparameters before the single
   final test evaluation. Test is touched **once**, at the end.

### 5.4 Ablations (§4.3 — one factor at a time)

| ID | Factor varied | Question it answers |
|---|---|---|
| A1 | Context length: 1, 2, 4, 8, 16, 32, full prefix | How far back does information extend? |
| A2 | Remove time gaps | Does timing add anything beyond event order? |
| A3 | Remove sensors | Confirms the negative result at full scale |
| A4 | Remove aggregate/cache features | Isolates the per-sequence adaptation gain |
| A5 | Remove severity | Isolates the within-run escalation signal |
| A6 | Architecture: GRU vs Transformer vs TCN at matched parameter count | Does attention beat recurrence here? |
| A7 | Temperature calibration on/off | How much of the gain is calibration? |
| A8 | Include decoy columns (telemetry, ambient) | Cost of not doing the column audit |
| A9 | Missing-value handling: median / indicator / none | Does the MCAR finding hold in practice? |
| A10 | Training position weighting | Does matching the test regime during training help? |
| A11 | Ensemble vs best single model | Is the blend worth the complexity? |

### 5.5 Error analysis (§4.3)

- Per-class Log Loss and per-class calibration (reliability diagram, ECE).
- Log Loss as a function of prefix length — does the model keep improving with more context?
- Log Loss as a function of the *current* event type — bursts (RECOVERY, COOLING_FAULT)
  should be easy; transitions out of a burst should be where the loss concentrates.
- Top-1 confusion matrix; which classes are systematically under-predicted.
- Head-to-head against the order-4 n-gram: which cases does the neural model win, which
  does it lose, and why.
- A few concrete worst-case prefixes with the predicted distribution shown.

### 5.6 Generative event-sequence analysis (§4.4 — required in report *and* slides)

Generator: the GRU trained on `(event, gap)` jointly, so it emits both the next event and
the next gap. If the full model depends on sensors, train a reduced event+time model for
this section, which the brief explicitly permits.

Procedure: take N = 300 held-out prefixes, generate M = 20 continuations of length L = 50
each by ancestral sampling from the predicted distribution, appending each sampled event back
into the history. Compare against the real continuations of the same prefixes.

Diagnostics (5 planned; ≥3 required, ≥1 order-sensitive):

| Aspect | Diagnostic | Order-sensitive |
|---|---|---|
| Marginal behaviour | Jensen–Shannon divergence between event-frequency distributions | no |
| Sequential structure | JS divergence between bigram and trigram distributions; overlap of top-20 motifs | **yes** |
| Longer-range structure | Run-length distribution comparison per event type | **yes** |
| Diversity / memorization | Unique-n-gram ratio, duplicate-continuation rate, nearest-neighbour similarity to training continuations | partly |
| Temporal behaviour | KS statistic between real and generated inter-arrival distributions; burst-length comparison | **yes** |

Decoding comparison: ancestral sampling vs temperature {0.7, 1.0, 1.3} vs top-k vs greedy.
Greedy is expected to collapse into RECOVERY→RECOVERY→… given the 0.734 self-transition —
that collapse is a good, concrete failure mode to show and discuss, and it demonstrates why
marginal realism alone is not sufficient evidence of a good generator.

---

## 6. Repository layout and reproducibility (10% of grade)

```
EventFlow-deep-learning-project/
├── README.md                  # setup, data placement, exact commands to reproduce
├── requirements.txt           # pinned versions
├── .gitignore                 # data/ is ignored — the CSV is 419 MB
├── data/                      # the three CSVs go here, not committed
├── src/eventflow/
│   ├── data.py                # loading, grouped folds, prefix-cut evaluation sets
│   ├── features.py            # causal feature builders (fit on train fold only)
│   ├── models/
│   │   ├── ngram.py           # hierarchical smoothed backoff
│   │   ├── gbm.py
│   │   ├── gru.py
│   │   ├── transformer.py
│   │   └── ensemble.py
│   ├── train.py               # one entry point, config-driven
│   ├── evaluate.py            # Log Loss, calibration, error analysis
│   └── generate.py            # rollouts + the five diagnostics
├── experiments/
│   ├── configs/*.yaml         # one file per reported experiment
│   └── results.csv            # THE experiment log cited in the report
├── notebooks/                 # 01_eda … 05_generation, for the narrative
├── reports/figures/
└── scripts/run_all.sh         # regenerates every reported number end to end
```

Rules: fixed seeds everywhere; every reported number has a row in `experiments/results.csv`
with config hash, fold, seed, metric; `run_all.sh` reproduces the report from the raw CSVs
with no manual steps.

---

## 7. Division of work

Three members, **A**, **B**, **C**. Each owns one model and one infrastructure area, so no
one is only writing or only coding. The oral exam is individual and covers the whole
pipeline, so ownership means "wrote it and can teach it", not "the only one who understands
it".

| | **A** — Data & classical | **B** — Recurrent & tuning | **C** — Attention & generation |
|---|---|---|---|
| **Infrastructure** | `data.py`, `features.py`, the shared fold/evaluation protocol | `train.py`, shared training loop, experiment logging, config system | Repo skeleton, `README`, `requirements.txt`, `run_all.sh`, final test evaluation |
| **Model** | n-gram reference + gradient-boosted trees | GRU / LSTM | Causal Transformer (+ TCN if time allows) |
| **Experiments** | A3, A4, A5, A8, A9 (feature-group ablations) | A1, A2, A6, A10 (context, time, architecture, weighting) | A7, A11 (calibration, ensemble) + all generative diagnostics |
| **Analysis** | EDA, column audit, error analysis by class and prefix length | Tuning study, overfitting control, seed variance | Generation quality, diversity/memorization, decoding comparison |
| **Report** | §Data & Representation, §Error Analysis | §Models, §Tuning & Rigor | §Generative Analysis, §Results table, §Reproducibility |
| **Slides** | Problem, data findings, features | Models, tuning, main results | Rollouts, diagnostics, conclusions |

**Shared, not owned by one person:** the final model choice, the results table, and the
report's narrative. Every section gets reviewed by the other two.

**Critical dependency:** A's validation protocol and feature pipeline block everyone. It
must land first, by ~26 November.

### Timeline (today is 20 November; deadline 10 December)

| Dates | Milestone |
|---|---|
| 20–26 Nov | A: folds + evaluation protocol + feature pipeline, merged and frozen. B & C: scaffold training loop and model skeletons against it. Everyone reproduces the n-gram and GBM reference numbers. |
| 27 Nov – 2 Dec | All three models trained and tuned on the shared protocol. Experiment log populated. First full results table. |
| 3–6 Dec | Ablations A1–A11. Error analysis. Generative rollouts and the five diagnostics. Ensemble. |
| 7–8 Dec | Final refit, single test evaluation, report writing, figures. |
| 9 Dec | Clean-clone reproduction test (fresh venv, `run_all.sh`), slide deck, internal dry run. |
| 10 Dec | Buffer; submit early in the day. |

**Before the oral exam:** each member re-runs another member's code end to end and explains
the other two models out loud. Expect to be asked about any part of the submission.

---

## 8. Risks

| Risk | Mitigation |
|---|---|
| Validation protocol does not match the test task, so all comparisons mislead | Fix the protocol first (§5.3) and verify it against the brief's prefix range |
| Leakage via preprocessing fitted on full data | Every fit happens inside the fold; one shared pipeline; review this specifically |
| Neural models overfit 6,500 sequences and lose to the GBM | Small models, dropout, early stopping, seed averaging; report it honestly if it happens — a well-evidenced negative result scores well |
| Chasing the last 0.01 of Log Loss instead of writing | The score is a small part of the grade; freeze modelling on 6 Dec |
| Generative section left to the end | C starts rollouts on 3 Dec at the latest; it is 10% of the report and required in the slides |
| One member can only explain their own part | Cross-review and the dry run on 9 Dec |

---

## 9. Immediate next steps

1. Move `eventflow_train.csv` (and later the two test files) into `data/`, git-ignored.
2. Initialise the repo with the layout in §6 and push the skeleton.
3. Implement `data.py` (grouped folds + prefix-cut evaluation) and lock the protocol.
4. Reproduce the reference ladder in §3 inside the repo, as the first rows of
   `experiments/results.csv`.
