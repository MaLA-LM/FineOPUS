#!/bin/bash
#SBATCH --job-name=af-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
# Usage: BASE_MODEL=<hf id or path> RUN_TAG=<tag> sbatch train.sbatch <corpus>
#   corpus: fineopus_stage6 | nllb | mala
# Writes models/<tag>/<corpus>/{adapter,merged}. Training resumes from the latest
# checkpoint in that directory if the job is requeued.
set -euo pipefail
: "${FINEOPUS_AF_ROOT:?}" "${FINEOPUS_REPO:?}" "${BASE_MODEL:?}" "${RUN_TAG:?}"
CORPUS=$1; shift
cd "$FINEOPUS_REPO/african_eval"
python train_lora.py \
  --corpus "$CORPUS" \
  --train-root "$FINEOPUS_AF_ROOT/data/train" \
  --eval-dir "$FINEOPUS_REPO/evaluation" \
  --base-model "$BASE_MODEL" \
  --langs "${LANGS:-all}" \
  --output "$FINEOPUS_AF_ROOT/models/$RUN_TAG/$CORPUS" "$@"
