#!/usr/bin/env bash
# Reproduce every reported number from the raw CSV files.
#
#   bash scripts/run_all.sh
#
# The stages run in the order they depend on each other: `select` reads what
# `tune` logged, and `cv` and `final` read what `select` froze. Each appends to
# experiments/results.csv and writes a log under experiments/logs/. Expect
# several hours end to end on a laptop.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
mkdir -p experiments/logs reports/figures artifacts

for stage in baselines models tune select noise ablations seeds cv final; do
  echo "=== stage: $stage ==="
  python3 -m eventflow.run --stage "$stage" 2>&1 | tee "experiments/logs/${stage}.log"
done

echo "=== which backend the LSTM result belonged to ==="
python3 scripts/check_lstm_backend.py 2>&1 | tee experiments/logs/lstm_backend.log
python3 scripts/relog_lstm_cpu.py     2>&1 | tee experiments/logs/lstm_cpu.log

echo "=== two more architectures: convolutions, and rotary positions ==="
python3 scripts/course_architectures.py 2>&1 | tee experiments/logs/course_architectures.log

echo "=== what the evaluation protocol is worth ==="
python3 scripts/protocol_effect.py 2>&1 | tee experiments/logs/protocol.log

echo "=== is there anything left to find: data ceiling, features, capacity ==="
python3 scripts/data_ceiling.py 2>&1 | tee experiments/logs/data_ceiling.log
python3 scripts/feature_audit.py 2>&1 | tee experiments/logs/feature_audit.log
python3 scripts/push_accuracy.py 2>&1 | tee experiments/logs/push_accuracy.log

echo "=== report tables ==="
python3 scripts/make_report_tables.py 2>&1 | tee experiments/logs/tables.log
python3 scripts/make_readme_figure.py
python3 scripts/make_result_figures.py

echo "=== error analysis and figures ==="
python3 -m eventflow.analysis 2>&1 | tee experiments/logs/analysis.log

echo "=== generative sequence analysis ==="
python3 -m eventflow.generate 2>&1 | tee experiments/logs/generate.log

# After the generation stage, because one figure draws the saved rollouts.
echo "=== figures for the report and slides ==="
python3 scripts/make_report_figures.py

# The test set is deliberately NOT scored here. It is a one-shot evaluation:
# running it again after seeing the first result would let it influence the
# final model. Run it by hand, once, when the model is frozen:
#
#     PYTHONPATH=. python3 -m eventflow.final_test
#
# It refuses to overwrite an existing experiments/final_test_results.json. The same code
# path can be rehearsed first, as often as you like, on a pseudo test set carved out of
# the training file -- which is what this line does:
echo "=== rehearsal of the test script on a pseudo test set ==="
python3 -m eventflow.final_test --dry-run 2>&1 | tee experiments/logs/dry_run.log

python3 -m eventflow.run --stage summary
