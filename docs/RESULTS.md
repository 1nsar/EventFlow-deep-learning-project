# Results in pictures

**Team ZAI** · EventFlow

Every chart on this page is drawn from the experiment log, not typed by hand:
`scripts/make_readme_figure.py` and `scripts/make_result_figures.py` read
`experiments/results.csv` and the stage logs, and `python3 -m eventflow.analysis` draws
the error-analysis figures. The report and the slides use print versions of the same
charts, plus the pipeline, data and rollout figures, drawn by
`scripts/make_report_figures.py` into `reports/figures/`. Lower log loss is better throughout. The charts are on
held-out training sequences; the provided test set was scored separately, once, and its
result is in [the last section](#9-the-provided-test-set).

**Contents:** [the ladder](#1-from-the-class-prior-to-the-submitted-blend) ·
[position encoding](#2-the-change-that-mattered-most) ·
[training curves](#3-how-the-three-deep-models-train) ·
[cross-validation](#4-does-the-ranking-hold-across-folds) ·
[seed pooling](#5-what-pooling-seeds-is-worth) ·
[the blend](#6-what-the-submitted-blend-is-made-of) ·
[calibration](#7-are-the-probabilities-honest) ·
[errors](#8-where-the-model-is-wrong) ·
[the test set](#9-the-provided-test-set)

---

## 1. From the class prior to the submitted blend

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/model_comparison_dark.png">
  <img src="img/model_comparison_light.png" alt="Validation log loss of every model from the class prior, 2.165, down to the submitted blend, 1.421" width="820">
</picture>

Grey rows are reference points; blue rows are our models. The provided template sees only
the current row and scores 1.726. Counting the last five events already beats it (1.630).
The submitted blend reaches **1.421**, with 53.9% top-1 and 80.2% top-3 accuracy.

## 2. The change that mattered most

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/position_encoding_dark.png">
  <img src="img/position_encoding_light.png" alt="Architecture comparison at one size, seed and budget: the Transformer with learned positions scores 1.5171, with rotary positions 1.4430" width="820">
</picture>

All rows use the same split, seed and training budget. With learned absolute positions the
Transformer is the weakest network (1.5171). With rotary positions, where attention
depends on how far apart two events are, it is the strongest (1.4430, and 1.4353 on a
second seed). The control row is the same hand-written attention code with learned
positions: it scores 1.5153, so the gain comes from the position encoding and not from
the rewrite. The GRU, the LSTM and the convolutional network land within 0.007 of each
other.

## 3. How the three deep models train

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/training_curves_dark.png">
  <img src="img/training_curves_light.png" alt="Early-stopping loss per epoch for the Transformer with learned positions, the GRU, and the Transformer with rotary positions" width="820">
</picture>

Loss on the early-stopping split for the three deep members of the blend, one seed each.
The dot marks the checkpoint that was kept. The learned-position Transformer and the GRU
reach their best at epochs 17 and 16 (1.508 and 1.452). The rotary Transformer keeps
improving until epoch 28 and reaches 1.434.

## 4. Does the ranking hold across folds?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/cv_folds_dark.png">
  <img src="img/cv_folds_light.png" alt="Log loss of each model in each of five cross-validation folds, with the mean" width="820">
</picture>

Each dot is one of five folds; the bar and the number are the mean. A model's score moves
by 0.007 to 0.014 from fold to fold, but the models move together: their order is the
same in every fold. The rotary Transformer beats the GRU by 0.019
to 0.021 in each of the five.

## 5. What pooling seeds is worth

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/seed_pooling_dark.png">
  <img src="img/seed_pooling_light.png" alt="Individual training seeds and their pooled prediction for the two Transformers and the GRU" width="820">
</picture>

Open circles are single training runs that differ only in the random seed; the filled dot
is their pooled prediction (a geometric mean of the calibrated probabilities). The seeds
are almost identical individually, yet pooling them is worth 0.018, 0.015 and 0.012. That
is more than blending different single-seed architectures gains (0.006), which is why
each architecture enters the blend as one pooled member.

## 6. What the submitted blend is made of

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/blend_weights_dark.png">
  <img src="img/blend_weights_light.png" alt="Blend weight of each member: rotary Transformer pool 0.766, GRU pool 0.168, trees 0.066, the other two zero" width="820">
</picture>

The weights are fitted on a held-back calibration split. The rotary pool carries 77% of
the blend, and it is the only member whose removal costs anything measurable (0.0162).
The blend is 0.0004 better than the rotary pool alone, which is less than we can resolve.
The other members are shown because they were part of the search.

## 7. Are the probabilities honest?

<img src="../reports/figures/reliability.png" alt="Reliability curve before and after temperature scaling" width="560">

Predicted confidence against observed accuracy for a single rotary Transformer. A
calibrated model lies on the diagonal. Log loss rewards calibration directly, so every
model is given one temperature fitted on held-back sequences; the blend's expected
calibration error is 0.005.

## 8. Where the model is wrong

<img src="../reports/figures/error_by_current_event.png" alt="Log loss by current event against how often that event repeats itself" width="560">

How hard a row is depends almost entirely on how often the current event repeats itself.
After `RECOVERY`, which repeats 74% of the time, the loss is 1.03. After
`LOAD_INCREASE`, which repeats 7% of the time, it is 1.99.

<img src="../reports/figures/error_vs_prefix.png" alt="Log loss against the length of the observed history, for the rotary Transformer and the n-gram" width="560">

A longer history does not help beyond the first hundred events: the loss is 1.422 at
90 to 109 events and 1.422 at 210 to 229. The count-based reference has the same shape,
about 0.20 higher.

<img src="../reports/figures/error_per_class.png" alt="Loss by true next event, and each class's share of the total loss" width="820">

Rare classes are individually expensive but contribute little in total. About half of the
loss comes from the four commonest classes.

<img src="../reports/figures/confusion.png" alt="Confusion matrix of true against predicted next event" width="620">

Three classes are never the single most likely prediction (`CONTROL_ALERT`,
`PRESSURE_WARNING`, `ROUTINE_CHECK`). Each is under 1.3% of rows, so under log loss this
is the correct behaviour, and it is why accuracy is a poor headline metric for this task.

## 9. The provided test set

The test set was scored once, after the model was frozen, by `eventflow/final_test.py`.
It asks for one prediction for each of 900 sequences.

| Model | Held-out split | Test set | Test top-1 | Test top-3 |
|---|---:|---:|---:|---:|
| Smoothed n-gram, order 5 | 1.630 | 1.653 | 50.7% | 73.0% |
| Transformer, learned positions, 3 seeds pooled | 1.489 | 1.497 | 53.9% | 77.4% |
| Gradient-boosted trees | 1.476 | 1.475 | 56.4% | 79.1% |
| GRU, 5 seeds pooled | 1.440 | 1.460 | 54.9% | 79.1% |
| Transformer, rotary positions, 5 seeds pooled | 1.422 | 1.441 | 55.0% | 80.1% |
| **Submitted blend** | **1.421** | **1.440** | **55.8%** | **80.2%** |

The submitted blend scores **1.440**, with a 95% bootstrap interval of [1.357, 1.519].
The interval is wide because it rests on 900 predictions where the held-out split has
122,705, and it contains the held-out estimate of 1.421. The models finish in the same
order by log loss on both. Accuracy orders them differently: the tree model has the
highest top-1 accuracy on the test set and only the fourth-best log loss.
