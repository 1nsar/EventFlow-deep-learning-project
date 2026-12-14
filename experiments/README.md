# Experiment outputs

Everything in this folder is written by the code, and the report's tables are generated
from these files by `scripts/make_report_tables.py`. Two things were changed after the
runs, and nothing else: the directory of the machine that ran them was removed from the
paths printed in the logs, and the rows of the feature audit were renamed from
`A7_feat_*` to `A11_feat_*` in `results.csv` to match the numbering used in the notebooks
(`logs/feature_audit.log` still shows the old names). No score was edited.

## The results log

| File | Written by | Contents |
|---|---|---|
| `results.csv` | every stage of `eventflow.run`, and the scripts below | one row per run: name, fold, seed, log loss, accuracy, configuration |
| `selected_config.json` | `--stage select`, then `--stage final` | the frozen configuration of the submitted model, with its seeds and blend weights |
| `logs/` | each stage | console output (see "The logs" below) |

Two columns of `results.csv` need a word. `code_version` is `nogit-dirty` in every row
because the experiments were run before the repository had its first commit; a row is
tied to its code by `name` and `config`. `device` is the accelerator of the session that
produced the row, so it reads `mps` for the count-based and tree models too, although
those always run on the CPU.

### The logs

`scripts/run_all.sh` writes one log per stage. The committed logs come from the runs that
produced the reported numbers, which were not all made in one pass:

| File | Covers |
|---|---|
| `full_run.log` | the first complete pass: baselines, models, tune, select, ablations, seeds, and the start of a cross-validation made before the rotary Transformer existed. It ends in an error in the logging code, fixed before the re-runs below |
| `baselines.log`, `noise.log`, `select.log` | those stages, re-run on their own |
| `tune_rotary.log` | the rotary sweep, added after the first pass |
| `cv.log`, `final.log` | cross-validation and the submitted model, re-run with the rotary Transformer; these supersede the same stages in `full_run.log` |
| `course_architectures.log`, `lstm_backend.log`, `lstm_cpu.log`, `feature_audit.log`, `push_accuracy.log` | the scripts of the same names |
| `analysis.log`, `generate.log` | error analysis and sequence generation |
| `dry_run.log`, `final_test.log` | the rehearsal and the one test evaluation |
| `notebooks_*.log` | notebook execution |

Where a run appears in two logs, `results.csv` keeps both rows and every table uses the
most recent one.

## Studies

| File | Written by | Question it answers |
|---|---|---|
| `column_information.json` | `scripts/make_report_figures.py` | what each sensor knows about the current event and about the next (mutual information, nats) |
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
| `generation_diagnostics.csv` | the diagnostics table, one row per decoding strategy; the n-gram statistics are computed at the size of the real corpus |
| `generation_examples.json` | example rollouts next to the real continuations |

## Test evaluation

| File | Written by | Contents |
|---|---|---|
| `dry_run_results.json` | `python3 -m eventflow.final_test --dry-run` | rehearsal on a pseudo test set carved from the training file |
| `final_test_results.json` | `python3 -m eventflow.final_test` | the one-shot score on the provided test set, for every member and the blend. The command refuses to overwrite this file; `--force` refits and scores again |
| `final_test_interval.json` | `python3 -m eventflow.final_test --interval` | bootstrap 95% interval of the test score, from the predictions saved in `artifacts/` by the evaluation (not committed); refits nothing |
| `logs/final_test.log` | the same run | the log of the one evaluation |
