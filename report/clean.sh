#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rm -f *.aux *.bbl *.blg *.fdb_latexmk *.fls *.log *.out *.toc *.lof *.lot *.synctex.gz
echo "Cleaned report build artifacts."
