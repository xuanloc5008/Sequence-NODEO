#!/usr/bin/env bash
set -Eeuo pipefail

# Compatibility wrapper. New runs should use run_pointode_pipeline.sh.
# Legacy positional API:
#   ./run_ed_to_es_gaussian_test.sh SEQUENCE_NPZ OUTPUT_ROOT [RAW_RESULT_DIR]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEQUENCE_NPZ="${1:-}"
OUTPUT_ROOT="${2:-}"
EXISTING_RAW_RESULT="${3:-}"

if [[ -z "$SEQUENCE_NPZ" || -z "$OUTPUT_ROOT" ]]; then
  echo "Usage: $0 SEQUENCE_NPZ OUTPUT_ROOT [RAW_RESULT_DIR]" >&2
  exit 2
fi

PATIENT_ID="$(basename "$SEQUENCE_NPZ")"
PATIENT_ID="${PATIENT_ID%_sequence.npz}"
RAW_NII="${RAW_NII:-}"
if [[ -z "$RAW_NII" ]]; then
  for candidate in \
    "/workspace/ACDC/database/testing/$PATIENT_ID/${PATIENT_ID}_4d.nii.gz" \
    "/workspace/ACDC/database/training/$PATIENT_ID/${PATIENT_ID}_4d.nii.gz"; do
    if [[ -f "$candidate" ]]; then
      RAW_NII="$candidate"
      break
    fi
  done
fi
if [[ -z "$RAW_NII" || ! -f "$RAW_NII" ]]; then
  echo "ERROR: set RAW_NII to the raw ${PATIENT_ID}_4d.nii.gz file." >&2
  exit 1
fi

MODE=register
if [[ "${RUN_GAUSSIAN:-0}" == "1" ]]; then
  MODE=gaussian
  if [[ "${RUN_SECTOR_CORRECTION:-1}" == "1" ]]; then
    MODE=full
  fi
fi

args=(
  --raw "$RAW_NII"
  --run-dir "$OUTPUT_ROOT"
  --sequence-npz "$SEQUENCE_NPZ"
  --mode "$MODE"
)
if [[ -n "$EXISTING_RAW_RESULT" ]]; then
  args+=(--raw-result "$EXISTING_RAW_RESULT")
fi

echo "NOTE: run_ed_to_es_gaussian_test.sh is a compatibility wrapper."
echo "      Prefer run_pointode_pipeline.sh --mode full|ablation."
exec "$SCRIPT_DIR/run_pointode_pipeline.sh" "${args[@]}"
