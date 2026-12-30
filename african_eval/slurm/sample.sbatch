#!/bin/bash
#SBATCH --job-name=af-sample
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# Sample 50,000 pairs per language and corpus from the full corpora.
# Needs FINEOPUS_AF_ROOT (working directory) and FINEOPUS_REPO (clone of this repository).
set -euo pipefail
: "${FINEOPUS_AF_ROOT:?}" "${FINEOPUS_REPO:?}"
cd "$FINEOPUS_REPO/african_eval"
python sample_corpora.py --langs "${LANGS:-all}" \
  --out "$FINEOPUS_AF_ROOT/data/train" \
  --flores "$FINEOPUS_AF_ROOT/data/benchmarks/FLORES-200" \
  --tmp "$FINEOPUS_AF_ROOT/tmp/download" --max-rows 50000 --workers 8
