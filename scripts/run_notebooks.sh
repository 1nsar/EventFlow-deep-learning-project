#!/usr/bin/env bash
# Execute the notebooks in place so that the committed copies carry their output.
#
#   bash scripts/run_notebooks.sh            # all four
#   bash scripts/run_notebooks.sh 02 03      # only these
#
# 01_eda reads the full training file and takes a few minutes; the other three
# read experiments/results.csv and the generation diagnostics, so they need the
# experiment stages to have been run first.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.

targets=("$@")
if [ ${#targets[@]} -eq 0 ]; then
  targets=(01 02 03 04)
fi

for t in "${targets[@]}"; do
  nb=$(ls notebooks/${t}_*.ipynb)
  echo "=== executing $nb ==="
  jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=3600 "$nb"
done
echo "done"
