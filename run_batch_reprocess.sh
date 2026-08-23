#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEST_SET_DIR="${SCRIPT_DIR}/nodeo-test-set"
LOG_DIR="${TEST_SET_DIR}/batch_logs"
mkdir -p "$LOG_DIR"

echo "============================================================"
echo "  Batch Reprocessing Post Mechanics for ACDC Test Set"
echo "============================================================"

SUCCESS_COUNT=0
FAIL_COUNT=0

for pdir in "$TEST_SET_DIR"/patient*; do
  if [ -d "$pdir" ]; then
    PATIENT_ID="$(basename "$pdir")"
    LOG_FILE="$LOG_DIR/${PATIENT_ID}_reprocess.log"
    echo "Processing $PATIENT_ID ..."
    
    if ./reprocess_post_mechanics.sh "$PATIENT_ID" "$pdir" > "$LOG_FILE" 2>&1; then
      echo "  ✓ $PATIENT_ID completed."
      ((SUCCESS_COUNT++)) || true
    else
      echo "  ✗ $PATIENT_ID failed (check log: $LOG_FILE)" >&2
      ((FAIL_COUNT++)) || true
    fi
  fi
done

echo "============================================================"
echo "  Batch Reprocessing Complete"
echo "  Successful: $SUCCESS_COUNT"
echo "  Failed:     $FAIL_COUNT"
echo "============================================================"
