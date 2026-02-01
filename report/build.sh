#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Build figures first (deterministic)
python3 scripts/make_figures.py

# Build PDF (latexmk preferred)
if command -v latexmk >/dev/null 2>&1; then
  latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
else
  pdflatex -interaction=nonstopmode -halt-on-error report.tex
  bibtex report || true
  pdflatex -interaction=nonstopmode -halt-on-error report.tex
  pdflatex -interaction=nonstopmode -halt-on-error report.tex
fi

echo "Built: report/report.pdf"
