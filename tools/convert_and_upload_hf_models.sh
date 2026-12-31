#!/usr/bin/env bash
#SBATCH --job-name=convert-upload-hf
#SBATCH --account=project_465002530
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00

set -euo pipefail

# sbatch runs a spool copy, so pass the source directory explicitly on submission.
SCRIPT_DIR="${FINEOPUS_HF_TOOLS_DIR:-}"
if [[ -z "$SCRIPT_DIR" ]]; then
    if [[ -n "${SLURM_JOB_ID:-}" && -f "${SLURM_SUBMIT_DIR:-}/tools/convert_and_upload_hf_models.py" ]]; then
        SCRIPT_DIR="$SLURM_SUBMIT_DIR/tools"
    elif [[ -n "${SLURM_JOB_ID:-}" && -f "${SLURM_SUBMIT_DIR:-}/convert_and_upload_hf_models.py" ]]; then
        SCRIPT_DIR="$SLURM_SUBMIT_DIR"
    else
        SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
    fi
fi
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)

# Help and dry-run work on the login node with only Python 3.9+ standard library.
# LUMI's /usr/bin/python3 may still be 3.6; prefer its available 3.11 binary.
PLAN_PYTHON="${HF_UPLOAD_PYTHON:-/usr/bin/python3.11}"
if ! command -v "$PLAN_PYTHON" >/dev/null 2>&1; then
    PLAN_PYTHON=python3
fi
NEED_CONVERTER=1
for arg in "$@"; do
    case "$arg" in
        --dry-run|-h|--help)
            exec "$PLAN_PYTHON" "$SCRIPT_DIR/convert_and_upload_hf_models.py" "$@" ;;
        --upload-only) NEED_CONVERTER=0 ;;
    esac
done

# CSC's pytorch module and evaluation/eval_env/bin/python are container
# launchers. Running the driver through either would nest the LAIF conversion
# container inside the CSC container, where singularity is unavailable.
if [[ -d /.singularity.d ]]; then
    echo "ERROR: Run this script on the host, outside the PyTorch container." >&2
    exit 1
fi
if [[ "$NEED_CONVERTER" == 1 ]] && ! command -v singularity >/dev/null 2>&1; then
    echo "ERROR: singularity is missing on the host PATH; conversion cannot start." >&2
    exit 1
fi
export PYTHONNOUSERSITE=1
UPLOAD_VENV="${HF_UPLOAD_VENV:-$REPO_ROOT/evaluation/tmp/hf_upload_host_env}"
if [[ ! -x "$UPLOAD_VENV/bin/python" ]]; then
    "$PLAN_PYTHON" -m venv "$UPLOAD_VENV"
fi
if ! "$UPLOAD_VENV/bin/python" -c 'from huggingface_hub import HfApi' >/dev/null 2>&1; then
    "$UPLOAD_VENV/bin/python" -m pip install 'huggingface_hub==0.33.0'
fi

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    mkdir -p "$REPO_ROOT/logs/convert_upload_hf"
    export FINEOPUS_HF_TOOLS_DIR="$SCRIPT_DIR"
    exec sbatch --chdir="$REPO_ROOT" \
        --output="$REPO_ROOT/logs/convert_upload_hf/%x_%j.out" \
        --error="$REPO_ROOT/logs/convert_upload_hf/%x_%j.err" \
        "$SCRIPT_DIR/convert_and_upload_hf_models.sh" "$@"
fi

export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-/scratch/project_462001427/cache/huggingface}"
export HF_XET_HIGH_PERFORMANCE=1
# Conversion/evaluation scripts use offline mode; this job needs Hub connectivity.
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_DATASETS_OFFLINE=0

echo "Job started: $(date --iso-8601=seconds)"
"$UPLOAD_VENV/bin/python" "$SCRIPT_DIR/convert_and_upload_hf_models.py" "$@"
echo "Job completed: $(date --iso-8601=seconds)"
