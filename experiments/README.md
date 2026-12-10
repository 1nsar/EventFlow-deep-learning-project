# Experiment outputs

Everything in this folder is written by the code; nothing is edited by hand. The report's
tables are generated from these files by `scripts/make_report_tables.py`.

## The results log

| File | Written by | Contents |
|---|---|---|
| `results.csv` | every stage of `eventflow.run`, and the scripts below | one row per run: name, fold, seed, log loss, accuracy, configuration |
| `selected_config.json` | `--stage select`, then `--stage final` | the frozen configuration of the submitted model, with its seeds and blend weights |
| `logs/` | each stage | console output, one file per stage |

## Studies

| File | Written by | Question it answers |
|---|---|---|
| `protocol_effect.json` | `scripts/protocol_effect.py` | how much the choice of scored positions changes a score |
| `lstm_backend_check.json` | `scripts/check_lstm_backend.py` | whether the LSTM result belonged to the model or to the accelerator |
| `course_architectures.json` | `scripts/course_architectures.py` | convolutions, and rotary against learned positions |
| `feature_audit.json` | `scripts/feature_audit.py` | whether six further feature groups help |
| `push_accuracy.json` | `scripts/push_accuracy.py` | whether larger recurrent models or a local cache help |
| `data_ceiling.json` | `scripts/data_ceiling.py` | how predictable the next event is at all |

## Error analysis

Written by `python3 -m eventflow.analysis`.

| File | Contents |
|---|---|
| `error_analysis_summary.json` | which model was analysed, its score and interval |
| `error_per_class.csv` | loss and share of total loss by true next event |
| `error_by_current_event.csv` | loss by current event, with its repeat probability |
| `confusion_matrix.csv` | true class against predicted class |
| `model_vs_ngram.csv` | where the sequence model beats the count-based reference |

## Sequence generation

Written by `python3 -m eventflow.generate`.

| File | Contents |
|---|---|
| `generation_diagnostics.csv` | the diagnostics table, one row per decoding strategy |
| `generation_examples.json` | example rollouts next to the real continuations |

## Test evaluation

| File | Written by | Contents |
|---|---|---|
| `dry_run_results.json` | `python3 -m eventflow.final_test --dry-run` | rehearsal on a pseudo test set carved from the training file |
| `final_test_results.json` | `python3 -m eventflow.final_test` | the one-shot score on the provided test set (present once that run has been made) |
