#!/bin/bash
#SBATCH --job-name=tar
#SBATCH --output=../logs/tar/%x_%j.out
#SBATCH --error=../logs/tar/%x_%j.err
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=3-00:00:00
#SBATCH --mem=8G
#SBATCH --account=project_462001509

set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash tar.sh pack INPUT_DIR OUTPUT.tar [--delete-source]
  bash tar.sh unpack INPUT.tar OUTPUT_DIR [--delete-source]
  bash tar.sh --help

Modes:
  pack     Create an uncompressed .tar archive containing INPUT_DIR itself.
           The output parent directory must exist; existing files are refused.
  unpack   Extract an archive into OUTPUT_DIR (created if needed).
           GNU tar also detects gzip/bzip2/xz compression automatically.
           Existing files are never overwritten. Failed extraction may leave
           partially extracted files in OUTPUT_DIR.

Source data is kept by default. --delete-source removes the input directory
(pack) or archive (unpack) only after the operation succeeds.

Slurm example (run from tools/):
  mkdir -p ../logs/tar
  sbatch tar.sh pack /path/to/data /path/to/data.tar
  sbatch tar.sh unpack /path/to/data.tar /path/to/restored
EOF
}

fail() {
  echo "Error: $*" >&2
  exit 1
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  usage
  exit 0
fi
if (( $# < 3 || $# > 4 )); then
  usage >&2
  exit 1
fi

MODE=$1
INPUT=$2
OUTPUT=$3
DELETE_SOURCE=false
if (( $# == 4 )); then
  [[ $4 == --delete-source ]] || fail "Unknown option: $4"
  DELETE_SOURCE=true
fi
[[ -n $INPUT && -n $OUTPUT ]] || fail "Input and output paths must not be empty."

TEMP_ARCHIVE=""
cleanup() {
  if [[ -n $TEMP_ARCHIVE ]]; then
    rm -f -- "$TEMP_ARCHIVE"
  fi
}
trap cleanup EXIT

start_time=$(date +%s)
echo "Job started at: $(date)"

case "$MODE" in
  pack)
    [[ -d $INPUT ]] || fail "Input directory does not exist: $INPUT"
    INPUT=$(realpath -e -- "$INPUT")
    [[ $INPUT != / ]] || fail "The root directory cannot be packed."
    OUTPUT_PARENT=$(realpath -e -- "$(dirname -- "$OUTPUT")")
    [[ -d $OUTPUT_PARENT ]] || fail "Output parent must be a directory."
    OUTPUT="$OUTPUT_PARENT/$(basename -- "$OUTPUT")"
    [[ ! -e $OUTPUT && ! -L $OUTPUT ]] || fail "Output already exists: $OUTPUT"
    [[ $OUTPUT != "$INPUT/"* ]] || fail "Archive must be outside the input directory."

    # Stage the archive so a failed tar command does not leave a final archive.
    TEMP_ARCHIVE=$(mktemp -- "$OUTPUT_PARENT/.tar-XXXXXXXXXX")
    echo "Packing $INPUT to $OUTPUT"
    tar -cf "$TEMP_ARCHIVE" -C "$(dirname -- "$INPUT")" -- "$(basename -- "$INPUT")"
    # A hard link publishes the archive without overwriting an existing path.
    ln -T -- "$TEMP_ARCHIVE" "$OUTPUT"
    rm -f -- "$TEMP_ARCHIVE"
    TEMP_ARCHIVE=""
    if [[ $DELETE_SOURCE == true ]]; then
      echo "Removing source directory: $INPUT"
      rm -rf -- "$INPUT"
    fi
    ;;
  unpack)
    [[ -f $INPUT ]] || fail "Input archive does not exist: $INPUT"
    INPUT=$(realpath -e -- "$INPUT")
    mkdir -p -- "$OUTPUT"
    OUTPUT=$(realpath -e -- "$OUTPUT")
    echo "Unpacking $INPUT to $OUTPUT"
    tar -xf "$INPUT" -C "$OUTPUT" --keep-old-files --no-same-owner --no-same-permissions
    if [[ $DELETE_SOURCE == true ]]; then
      echo "Removing source archive: $INPUT"
      rm -f -- "$INPUT"
    fi
    ;;
  *)
    fail "Unknown mode: $MODE (expected pack or unpack)."
    ;;
esac

end_time=$(date +%s)
duration=$((end_time - start_time))
echo "Job ended at: $(date)"
printf 'Job duration: %dd %02d:%02d:%02d\n' \
  "$((duration / 86400))" "$((duration / 3600 % 24))" \
  "$((duration / 60 % 60))" "$((duration % 60))"
