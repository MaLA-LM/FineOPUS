#!/bin/bash
# Train and evaluate one base model: base model (no training), then one LoRA model per corpus.
# Usage: bash run_all.sh <run_tag> <base_model>
# Run prepare_flores.py and sample.sbatch first (see ../README.md).
set -euo pipefail
: "${FINEOPUS_AF_ROOT:?}" "${FINEOPUS_REPO:?}"
export RUN_TAG=$1 BASE_MODEL=$2
mkdir -p logs
evals=("$(sbatch --parsable --export=ALL eval.sbatch base "$BASE_MODEL")")
for corpus in fineopus_stage6 nllb mala; do
  t=$(sbatch --parsable --export=ALL train.sbatch "$corpus")
  e=$(sbatch --parsable --export=ALL --dependency=afterok:$t \
      eval.sbatch "$corpus" "$FINEOPUS_AF_ROOT/models/$RUN_TAG/$corpus/merged")
  echo "$corpus: train $t, eval $e"
  evals+=("$e")
done
sbatch --dependency=afterok:$(IFS=:; echo "${evals[*]}") score.sbatch "$RUN_TAG"
