#!/usr/bin/env bash
# Regenerate the report tables and compile the PDFs.
#
#   bash scripts/build_report.sh
#
# The report and the slides each exist in two designs that share one text:
# report.tex / slides.tex, and report_mbzuai.tex / slides_mbzuai.tex in the
# colours of the university's website. The text is in report_body.tex and
# slides_body.tex. slides_mbzuai_lean.tex is a shorter cut of the second deck,
# with its frames in slides_body_lean.tex. The figures for all of them come
# from scripts/make_report_figures.py.
#
# Needs `tectonic` on PATH (brew install tectonic). Intermediates go to
# reports/build/ (git-ignored); the PDFs land next to their sources. The ones
# in the second design are committed, because the report PDF is itself a
# deliverable; report.pdf and slides.pdf are built but git-ignored.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.

python3 scripts/make_report_tables.py

mkdir -p reports/build
for doc in report slides report_mbzuai slides_mbzuai slides_mbzuai_lean; do
  echo "=== compiling ${doc}.tex ==="
  ( cd reports && tectonic -X compile "${doc}.tex" --outdir build )
  cp "reports/build/${doc}.pdf" "reports/${doc}.pdf"
done

python3 - <<'PY'
import pypdf
for doc in ("report", "slides", "report_mbzuai", "slides_mbzuai", "slides_mbzuai_lean"):
    pages = [p.extract_text() or "" for p in pypdf.PdfReader(f"reports/{doc}.pdf").pages]
    n = len(pages)
    note = ""
    if doc.startswith("report"):
        # The limit excludes the cover and the references, which start a new page.
        refs = next((i for i, t in enumerate(pages) if t.lstrip().startswith("References")
                     or "\nReferences\n" in t[:200]), n)
        note = "  (cover + %d content pages + %d of references; the brief allows 5-8)" % (refs - 1, n - refs)
    print(f"reports/{doc}.pdf: {n} pages{note}")
PY
