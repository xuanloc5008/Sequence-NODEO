#!/usr/bin/env bash
# =============================================================================
#  run_batch_acdc_dataset.sh
#  Batch processing for entire ACDC dataset (testing + training sets).
#
#  Runs master 4D workflow (Preprocessing -> Bidirectional PointODE -> Merge ->
#  Topology Correction -> Sector Correction -> Mechanics & Strain -> Plots)
#  for every patient in testing (patient101..patient150) and training (patient001..patient100).
#
#  Usage:
#    ./run_batch_acdc_dataset.sh [MODE: testing|training|all] [OUTPUT_ROOT]
#
#  Examples:
#    # Run all testing set (50 patients) on GPU cuda:0
#    DEVICE=cuda:0 ./run_batch_acdc_dataset.sh testing /Volumes/Transcend/NODEO_runs
#
#    # Run all training set (100 patients) on GPU cuda:0
#    DEVICE=cuda:0 ./run_batch_acdc_dataset.sh training /Volumes/Transcend/NODEO_runs
#
#    # Run both datasets (150 patients total)
#    DEVICE=cuda:0 ./run_batch_acdc_dataset.sh all /Volumes/Transcend/NODEO_runs
# =============================================================================
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NODEO_REPO="${NODEO_REPO:-$SCRIPT_DIR}"

MODE="${1:-testing}"     # testing, training, or all
OUTPUT_ROOT="${2:-/Volumes/Transcend/NODEO_runs}"

ACDC_TESTING_DIR="${ACDC_TESTING_DIR:-/workspace/ACDC/database/testing}"
ACDC_TRAINING_DIR="${ACDC_TRAINING_DIR:-/Transcend/ACDC/database/training}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
DEVICE="${DEVICE:-cuda:0}"
EPOCHES="${EPOCHES:-300}"
NUM_POINTS="${NUM_POINTS:-8192}"

cd "$NODEO_REPO"
export MPLBACKEND=Agg

echo "============================================================"
echo "  ACDC Batch Processing Pipeline"
echo "============================================================"
echo "  Mode:        $MODE"
echo "  Testing Dir: $ACDC_TESTING_DIR"
echo "  Training Dir:$ACDC_TRAINING_DIR"
echo "  Output Root: $OUTPUT_ROOT"
echo "  Device:      $DEVICE"
echo "  Epochs:      $EPOCHES | Points: $NUM_POINTS"
echo "============================================================"

# Gather list of patient directories
TARGET_DIRS=()
if [[ "$MODE" == "testing" || "$MODE" == "all" ]]; then
  if [[ -d "$ACDC_TESTING_DIR" ]]; then
    while IFS= read -r -d '' pdir; do
      TARGET_DIRS+=("$pdir")
    done < <(find "$ACDC_TESTING_DIR" -maxdepth 1 -mindepth 1 -type d -name "patient*" -print0 | sort -z)
  fi
fi

if [[ "$MODE" == "training" || "$MODE" == "all" ]]; then
  if [[ -d "$ACDC_TRAINING_DIR" ]]; then
    while IFS= read -r -d '' pdir; do
      TARGET_DIRS+=("$pdir")
    done < <(find "$ACDC_TRAINING_DIR" -maxdepth 1 -mindepth 1 -type d -name "patient*" -print0 | sort -z)
  fi
fi

TOTAL_PATIENTS=${#TARGET_DIRS[@]}
echo "Found $TOTAL_PATIENTS patient(s) to process."
if (( TOTAL_PATIENTS == 0 )); then
  echo "ERROR: No patient directories found for mode '$MODE'" >&2
  exit 1
fi

LOG_SUMMARY_DIR="$OUTPUT_ROOT/batch_logs"
mkdir -p "$LOG_SUMMARY_DIR"
SUMMARY_CSV="$OUTPUT_ROOT/acdc_dataset_mechanics_summary.csv"

# Header for global summary CSV
if [[ ! -f "$SUMMARY_CSV" ]]; then
  echo "patient_id,dataset_split,myo_dice_es,myo_mcd_mm,rv_dice_es,rv_mcd_mm,lv_dice_es,lv_mcd_mm,closure_error_mm,myo_vol_ed,lv_vol_ed,lvef_percent,peak_ecc,peak_err,topology_errors_after" > "$SUMMARY_CSV"
fi

SUCCESS_COUNT=0
FAIL_COUNT=0

for (( i=0; i<TOTAL_PATIENTS; i++ )); do
  PDIR="${TARGET_DIRS[$i]}"
  PATIENT_ID="$(basename "$PDIR")"
  RAW_NII="$PDIR/${PATIENT_ID}_4d.nii.gz"
  RUN_DIR="$OUTPUT_ROOT/$PATIENT_ID"
  SPLIT="testing"
  if [[ "$PDIR" == *"/training/"* ]]; then
    SPLIT="training"
  fi

  echo ""
  echo "------------------------------------------------------------"
  echo "  [$((i+1))/$TOTAL_PATIENTS] Processing $PATIENT_ID ($SPLIT)"
  echo "  Source: $RAW_NII"
  echo "  Target: $RUN_DIR"
  echo "------------------------------------------------------------"

  if [[ ! -f "$RAW_NII" ]]; then
    echo "  [WARN] Skipping $PATIENT_ID ($RAW_NII missing)" >&2
    ((FAIL_COUNT++)) || true
    continue
  fi

  PATIENT_LOG="$LOG_SUMMARY_DIR/${PATIENT_ID}_batch.log"

  if ./run_master_workflow.sh "$PATIENT_ID" "$PDIR" "$RUN_DIR" 2>&1 | tee "$PATIENT_LOG"; then
    echo "  ✓ $PATIENT_ID completed successfully."
    ((SUCCESS_COUNT++)) || true

    # Extract summary metrics into global summary CSV
    "$PYTHON_BIN" - "$PATIENT_ID" "$SPLIT" "$RUN_DIR" "$SUMMARY_CSV" <<'PY'
import sys, os, csv

patient_id = sys.argv[1]
split = sys.argv[2]
run_dir = sys.argv[3]
summary_csv = sys.argv[4]

endpoint_csv = os.path.join(run_dir, "results", "bidirectional_merged", patient_id, "endpoint_metrics.csv")
recovery_csv = os.path.join(run_dir, "mechanics", "cycle_recovery_metrics.csv")
ttp_csv = os.path.join(run_dir, "mechanics", "time_to_peak.csv")

def read_dict(path):
    if not os.path.exists(path): return []
    with open(path, newline="") as f: return list(csv.DictReader(f))

ep_rows = read_dict(endpoint_csv)
rec_rows = read_dict(recovery_csv)
ttp_rows = read_dict(ttp_csv)

# Extract ES metrics for MYO, RV, LV
myo_dice, myo_mcd = "nan", "nan"
rv_dice, rv_mcd = "nan", "nan"
lv_dice, lv_mcd = "nan", "nan"

for r in ep_rows:
    if r.get("direction") == "ED_to_ES":
        lbl = r.get("label")
        if lbl == "2": myo_dice, myo_mcd = r.get("dice", "nan"), r.get("mcd_mm", "nan")
        elif lbl == "1": rv_dice, rv_mcd = r.get("dice", "nan"), r.get("mcd_mm", "nan")
        elif lbl == "3": lv_dice, lv_mcd = r.get("dice", "nan"), r.get("mcd_mm", "nan")

rec = rec_rows[0] if rec_rows else {}
closure_err = rec.get("point_cloud_closure_error_mm", "nan")
myo_vol = rec.get("myo_volume_ed_mm3", "nan")
lv_ed = float(rec.get("lv_volume_ed_mm3", "0"))
lv_last = float(rec.get("lv_volume_last_mm3", "0"))
lvef = "%.2f" % (((lv_ed - lv_last) / lv_ed * 100.0) if lv_ed > 0 else 0.0)

# Extract peak Ecc and Err
ecc_vals = [float(r["peak_value"]) for r in ttp_rows if r.get("metric") == "E_cc" and r.get("structure") == "myo"]
err_vals = [float(r["peak_value"]) for r in ttp_rows if r.get("metric") == "E_rr" and r.get("structure") == "myo"]

peak_ecc = "%.4f" % min(ecc_vals) if ecc_vals else "nan"
peak_err = "%.4f" % max(err_vals) if err_vals else "nan"

with open(summary_csv, "a", newline="") as f:
    w = csv.writer(f)
    w.writerow([
        patient_id, split, myo_dice, myo_mcd, rv_dice, rv_mcd, lv_dice, lv_mcd,
        closure_err, myo_vol, lv_ed, lvef, peak_ecc, peak_err, 0
    ])
PY
  else
    echo "  ✗ $PATIENT_ID failed (check log: $PATIENT_LOG)" >&2
    ((FAIL_COUNT++)) || true
  fi

done

echo ""
echo "============================================================"
echo "  ACDC Batch Processing Complete"
echo "============================================================"
echo "  Mode:             $MODE"
echo "  Total Patients:   $TOTAL_PATIENTS"
echo "  Successful:       $SUCCESS_COUNT"
echo "  Failed:           $FAIL_COUNT"
echo "  Summary CSV:      $SUMMARY_CSV"
echo "============================================================"
