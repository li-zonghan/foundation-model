#!/bin/sh
# Draw all figures from the files in data/. Usage: sh src/figures/run_all.sh
cd "$(dirname "$0")" || exit 1
for figure in fig3 fig4 fig5 fig6 figS1; do
  Rscript "$figure.R" || exit 1
done
