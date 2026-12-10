#!/usr/bin/env bash
# Regenerate the report tables and compile both PDFs.
#
#   bash scripts/build_report.sh
#
# Needs `tectonic` on PATH (brew install tectonic). Intermediates go to
# reports/build/ (git-ignored); the two PDFs land next to their sources, where
# they are committed, because the report PDF is itself a deliverable.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.

python3 scripts/make_report_tables.py

mkdir -p reports/build
for doc in report slides; do
  echo "=== compiling ${doc}.tex ==="
  ( cd reports && tectonic -X compile "${doc}.tex" --outdir build )
  cp "reports/build/${doc}.pdf" "reports/${doc}.pdf"
done

python3 - <<'PY'
import pypdf
for doc in ("report", "slides"):
    n = len(pypdf.PdfReader(f"reports/{doc}.pdf").pages)
    note = "  (cover + %d content pages; the brief allows 5-8)" % (n - 1) if doc == "report" else ""
    print(f"reports/{doc}.pdf: {n} pages{note}")
PY
