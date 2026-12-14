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

# Run the notebooks with the interpreter that runs everything else. A kernel
# called "python3" that is registered for the user may point at a different
# Python, so a kernel for this interpreter is registered in a temporary place
# and used by name.
kernels=$(mktemp -d)
trap 'rm -rf "$kernels"' EXIT
python3 -m ipykernel install --prefix "$kernels" --name eventflow >/dev/null 2>&1
export JUPYTER_PATH="$kernels/share/jupyter"

for t in "${targets[@]}"; do
  nb=$(ls notebooks/${t}_*.ipynb)
  echo "=== executing $nb ==="
  python3 -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=3600 \
    --ExecutePreprocessor.kernel_name=eventflow "$nb"
done
echo "done"
