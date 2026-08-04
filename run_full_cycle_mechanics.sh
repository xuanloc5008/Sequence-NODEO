#!/usr/bin/env bash
set -Eeuo pipefail

# Full-cycle ACDC workflow: raw 4D -> ED-to-ES-to-ED PointODE -> propagated
# labels -> RV regional mechanics + MYO strain + time-to-peak + closure QC.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
INPUT=""
RUN_DIR=""
STAGE="all"
LABEL_PATH=""

usage() {
  cat <<'EOF'
Usage:
  ./run_full_cycle_mechanics.sh --input PATIENT_DIR_OR_4D_NII --run-dir DIR [options]

Options:
  --stage preprocess   Only create the cropped sequence NPZ
  --stage register     Preprocess and run ED->ES->ED registration
  --stage mechanics    Reuse an existing full-cycle registration
  --stage all          Run all stages (default)
  --label-path FILE    Corrected propagated labels used for anatomy/QC

Production parameters remain overridable through environment variables, e.g.
DEVICE=cuda:0 NUM_POINTS=12288 EPOCHES=1200 LAMBDA_CYCLE_CLOSURE=0.1.
EOF
}

while (($#)); do
  case "$1" in
    --input) INPUT="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    --label-path) LABEL_PATH="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$INPUT" && -n "$RUN_DIR" ]] || { usage >&2; exit 2; }
case "$STAGE" in preprocess|register|mechanics|all) ;; *) echo "ERROR: invalid stage $STAGE" >&2; exit 2 ;; esac

if [[ -d "$INPUT" ]]; then
  PATIENT_ID="$(basename "$INPUT")"
  RAW_NII="$INPUT/${PATIENT_ID}_4d.nii.gz"
else
  RAW_NII="$INPUT"
  PATIENT_ID="$(basename "$RAW_NII")"
  PATIENT_ID="${PATIENT_ID%_4d.nii.gz}"
fi
[[ -f "$RAW_NII" ]] || { echo "ERROR: raw NIfTI not found: $RAW_NII" >&2; exit 1; }

SEQUENCE_NPZ="$RUN_DIR/preprocessed/${PATIENT_ID}_sequence.npz"
RESULT_DIR="$RUN_DIR/results/${PATIENT_ID}"
MECHANICS_DIR="$RESULT_DIR/mechanics"
cd "$SCRIPT_DIR"

run_preprocess() {
  mkdir -p "$RUN_DIR/preprocessed" "$RUN_DIR/previews"
  "$PYTHON_BIN" PreprocessACDCSequence.py \
    --single_file "$RAW_NII" \
    --output_dir "$RUN_DIR/preprocessed" \
    --preview_dir "$RUN_DIR/previews" \
    --preview_frames 6 \
    --roi_source labels \
    --roi_labels 1 2 3 \
    --roi_margin 8 \
    --target_xy_spacing 1.8 1.8
}

run_registration() {
  MECHANICS_LABEL_PATH="$LABEL_PATH" \
  REGISTRATION_MODE=full_cycle \
  RUN_MECHANICS=0 \
  NODEO_REPO="$SCRIPT_DIR" \
  "$SCRIPT_DIR/run_patient_pointode_end_to_end.sh" "$RAW_NII" "$RUN_DIR"
}

run_mechanics() {
  [[ -f "$SEQUENCE_NPZ" ]] || { echo "ERROR: missing $SEQUENCE_NPZ" >&2; exit 1; }
  [[ -f "$RESULT_DIR/pointcloud_trajectory.npz" ]] || {
    echo "ERROR: missing full-cycle trajectory in $RESULT_DIR" >&2; exit 1;
  }
  local args=(
    --sequence_npz "$SEQUENCE_NPZ"
    --result_dir "$RESULT_DIR"
    --output_dir "$MECHANICS_DIR"
    --material_neighbors 8
    --myo_neighbors 32
    --rv_neighbors 24
    --regularization 0.001
    --label_distance_sigma_mm 2.5
    --material_support_sigma_mm 5.0
  )
  [[ -z "$LABEL_PATH" ]] || args+=(--label_path "$LABEL_PATH")
  "$PYTHON_BIN" Cardiac4DMechanics.py "${args[@]}"
}

case "$STAGE" in
  preprocess) run_preprocess ;;
  register) run_registration ;;
  mechanics) run_mechanics ;;
  all)
    MECHANICS_LABEL_PATH="$LABEL_PATH" \
    REGISTRATION_MODE=full_cycle \
    RUN_MECHANICS=1 \
    NODEO_REPO="$SCRIPT_DIR" \
    "$SCRIPT_DIR/run_patient_pointode_end_to_end.sh" "$RAW_NII" "$RUN_DIR"
    ;;
esac

echo "=== Full-cycle workflow complete: $STAGE ==="
echo "Patient:   $PATIENT_ID"
echo "Sequence:  $SEQUENCE_NPZ"
echo "Result:    $RESULT_DIR"
echo "Mechanics: $MECHANICS_DIR"
