#!/bin/bash
#SBATCH --job-name=af-score
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# Usage: sbatch score.sbatch <run_tag>
#   AfriCOMET and SSA-COMET on the saved predictions, paired bootstrap against Stage 6,
#   then the per-language tables.
set -euo pipefail
: "${FINEOPUS_AF_ROOT:?}" "${FINEOPUS_REPO:?}"
R="$FINEOPUS_AF_ROOT/results/$1"
cd "$FINEOPUS_REPO/african_eval"
python score_extra.py comet "$R" --name africomet
python score_extra.py comet "$R" --name ssacomet
python score_extra.py bootstrap "$R" --baseline fineopus_stage6
python aggregate_results.py "$R"
