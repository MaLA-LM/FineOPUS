#!/bin/bash
#SBATCH --job-name=af-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# Usage: RUN_TAG=<tag> sbatch eval.sbatch <system name> <model dir or hf id>
#   FLORES-200 devtest with evaluation/mt_eval.py. FEW_SHOT=0 (default) matches the
#   training prompt; FEW_SHOT=3 gives the 3-example prompt.
set -euo pipefail
: "${FINEOPUS_AF_ROOT:?}" "${FINEOPUS_REPO:?}" "${RUN_TAG:?}"
NAME=$1; MODEL=$2
OUT="$FINEOPUS_AF_ROOT/results/$RUN_TAG/$NAME"
FLORES_CODES=$(cd "$FINEOPUS_REPO/african_eval" && python -c "
from langs import parse_langs
print(','.join(parse_langs('${LANGS:-all}').values()))")
# Generation and COMET run as two processes: the vLLM engine keeps the GPU when
# mt_eval.py re-executes itself for COMET, which then runs out of memory.
python "$FINEOPUS_REPO/evaluation/mt_eval.py" \
  --model "$MODEL" --model-name "$NAME" --checkpoint-name final \
  --data-root "$FINEOPUS_AF_ROOT/data/benchmarks" --datasets FLORES-200 \
  --languages "$FLORES_CODES" --few-shot "${FEW_SHOT:-0}" --no-comet \
  --output-dir "$OUT"
python "$FINEOPUS_REPO/evaluation/mt_eval.py" score-comet \
  --checkpoint-dir "$OUT" --model Unbabel/wmt22-comet-da --batch-size 8 --gpus 1
