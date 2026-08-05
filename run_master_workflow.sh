#!/usr/bin/env bash
# =============================================================================
#  run_master_workflow.sh
#  Master End-to-End Workflow: Raw 4D NIfTI -> Preprocessing -> Bidirectional PointODE
#  -> Topology & Sector Correction -> 4D Cardiac Mechanics & Clinical Biomarkers -> Plots
#
#  Usage:
#    ./run_master_workflow.sh [PATIENT_ID] [PATIENT_DATA_DIR] [RUN_DIR]
#
#  Example:
#    ./run_master_workflow.sh patient105 /Volumes/Transcend/ACDC/database/testing/patient105 /Volumes/Transcend/NODEO_runs/patient105
# =============================================================================
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NODEO_REPO="${NODEO_REPO:-$SCRIPT_DIR}"

PATIENT_ID="${1:-patient105}"
PATIENT_DATA_DIR="${2:-/Volumes/Transcend/ACDC/database/testing/${PATIENT_ID}}"
RUN_DIR="${3:-/Volumes/Transcend/NODEO_runs/${PATIENT_ID}}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
DEVICE="${DEVICE:-cuda:0}"         # use cuda:0 or cpu

NUM_POINTS="${NUM_POINTS:-8192}"
EPOCHES="${EPOCHES:-300}"
N_CIRC_SECTORS="${N_CIRC_SECTORS:-6}"
N_LONG_LEVELS="${N_LONG_LEVELS:-3}"
SIGMA_MM="${SIGMA_MM:-5.0}"

RAW_NII="${PATIENT_DATA_DIR}/${PATIENT_ID}_4d.nii.gz"
PREPROCESS_DIR="$RUN_DIR/preprocessed"
PREVIEW_DIR="$RUN_DIR/previews"
PREPROCESS_GIF_DIR="$RUN_DIR/preprocess_gifs"
RESULT_DIR="$RUN_DIR/results"
SEQUENCE_NPZ="$PREPROCESS_DIR/${PATIENT_ID}_sequence.npz"
ED_TO_ES_ROOT="$RESULT_DIR/ed_to_es"
ES_TO_ED_ROOT="$RESULT_DIR/es_to_ed"
MERGED_ROOT="$RESULT_DIR/bidirectional_merged"
PATIENT_RESULT_DIR="$MERGED_ROOT/$PATIENT_ID"
MECHANICS_DIR="$RUN_DIR/mechanics"

echo "============================================================"
echo "  NODEO Master Workflow — $PATIENT_ID"
echo "============================================================"
echo "  Data Dir:    $PATIENT_DATA_DIR"
echo "  Run Dir:     $RUN_DIR"
echo "  Device:      $DEVICE"
echo "  Points:      $NUM_POINTS | Epochs: $EPOCHES"
echo "============================================================"

mkdir -p "$PREPROCESS_DIR" "$PREVIEW_DIR" "$PREPROCESS_GIF_DIR" \
         "$RESULT_DIR" "$ED_TO_ES_ROOT" "$ES_TO_ED_ROOT" "$MERGED_ROOT" \
         "$MECHANICS_DIR"
cd "$NODEO_REPO"
export MPLBACKEND=Agg

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Preprocessing
# ─────────────────────────────────────────────────────────────────────────────
echo -e "\n>>> STEP 1/6: Preprocessing Raw 4D Sequence"
mapfile -d '' DISCOVERED_LABELS < <(
  find "$PATIENT_DATA_DIR" -maxdepth 1 -type f \
    \( -name "${PATIENT_ID}_frame*_gt.nii.gz" -o -name "${PATIENT_ID}_frame*_gt.nii" \) \
    -print0 | sort -z
)

"$PYTHON_BIN" PreprocessACDCSequence.py \
  --single_file "$RAW_NII" \
  --label_paths "${DISCOVERED_LABELS[@]}" \
  --output_dir "$PREPROCESS_DIR" \
  --preview_dir "$PREVIEW_DIR" \
  --preview_frames 6 \
  --roi_source labels \
  --roi_labels 1 2 3 \
  --roi_margin 8 \
  --target_xy_spacing 1.8 1.8

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Bidirectional PointODE Registration (ED -> ES & ES -> ED)
# ─────────────────────────────────────────────────────────────────────────────
echo -e "\n>>> STEP 2/6: PointODE Registration ED -> ES (Forward Arc)"
"$PYTHON_BIN" PointCloudSequentialRegistration.py \
  --sequence_patterns "$SEQUENCE_NPZ" \
  --patient_ids "$PATIENT_ID" \
  --device "$DEVICE" \
  --registration_dim 3 \
  --point_sampling gradient \
  --num_points "$NUM_POINTS" \
  --epoches "$EPOCHES" \
  --savepath "$ED_TO_ES_ROOT" \
  --source_frame ed \
  --target_frame es \
  --sequence_to_target \
  --no_final_gif \
  --no_final_pointcloud_gif

echo -e "\n>>> STEP 3/6: PointODE Registration ES -> ED (Backward Wrapped Arc)"
"$PYTHON_BIN" PointCloudSequentialRegistration.py \
  --sequence_patterns "$SEQUENCE_NPZ" \
  --patient_ids "$PATIENT_ID" \
  --device "$DEVICE" \
  --registration_dim 3 \
  --point_sampling gradient \
  --num_points "$NUM_POINTS" \
  --epoches "$EPOCHES" \
  --savepath "$ES_TO_ED_ROOT" \
  --source_frame es \
  --target_frame ed \
  --sequence_to_target \
  --wrap_to_target \
  --no_final_gif \
  --no_final_pointcloud_gif

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: Bidirectional Merge + Gaussian Topology Correction
# ─────────────────────────────────────────────────────────────────────────────
echo -e "\n>>> STEP 4/6: Bidirectional Merge & Gaussian Topology Correction"
"$PYTHON_BIN" MergeBidirectionalPointCloudResults.py \
  --sequence_npz "$SEQUENCE_NPZ" \
  --ed_to_es_dir "$ED_TO_ES_ROOT/$PATIENT_ID" \
  --es_to_ed_dir "$ES_TO_ED_ROOT/$PATIENT_ID" \
  --output_dir "$PATIENT_RESULT_DIR" \
  --slice_axis z \
  --gif_duration 0.35

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: Sector Area Correction (2D Slice Sector Interpolation)
# ─────────────────────────────────────────────────────────────────────────────
echo -e "\n>>> STEP 5/6: Sector Area Correction (2D Sector Interpolation)"
"$PYTHON_BIN" SectorCorrectNODEOLabels.py \
  --input "$PATIENT_RESULT_DIR/final_labels_sequence.nii.gz" \
  --output_dir "$PATIENT_RESULT_DIR" \
  --output_name "final_labels_sequence_sector_corrected.nii.gz" \
  --rv_deformation_dir "$ED_TO_ES_ROOT/$PATIENT_ID" \
  --save_gif

cp "$PATIENT_RESULT_DIR/final_labels_sequence_sector_corrected.nii.gz" \
   "$PATIENT_RESULT_DIR/final_labels_sequence.nii.gz"

# ─────────────────────────────────────────────────────────────────────────────
# STEP 6: Compute 4D Cardiac Mechanics, Strain, Clinical Metrics & Render Plots
# ─────────────────────────────────────────────────────────────────────────────
echo -e "\n>>> STEP 6/6: Computing 4D Mechanics, Clinical Biomarkers & Plotting"
"$PYTHON_BIN" ComputeCardiacMechanics.py \
  --sequence_npz "$SEQUENCE_NPZ" \
  --merge_dir "$PATIENT_RESULT_DIR" \
  --trajectory_dir "$ED_TO_ES_ROOT/$PATIENT_ID" \
  --df_dir "$ED_TO_ES_ROOT/$PATIENT_ID" \
  --output_dir "$MECHANICS_DIR" \
  --n_circ_sectors "$N_CIRC_SECTORS" \
  --n_long_levels "$N_LONG_LEVELS" \
  --sigma_mm "$SIGMA_MM"

echo "============================================================"
echo "  WORKFLOW COMPLETED SUCCESSFULLY FOR $PATIENT_ID"
echo "============================================================"
echo "  Outputs:"
echo "    - Corrected 4D NIfTI Labels: $PATIENT_RESULT_DIR/final_labels_sequence.nii.gz"
echo "    - 4D Label Propagation GIF:  $PATIENT_RESULT_DIR/bidirectional_label_propagation.gif"
echo "    - Sector Correction GIF:     $PATIENT_RESULT_DIR/nodeo_sector_correction.gif"
echo "    - RV Mechanics CSV:          $MECHANICS_DIR/rv_regional_mechanics.csv"
echo "    - MYO Strain CSV:            $MECHANICS_DIR/myo_sector_strain.csv"
echo "    - Time-to-Peak CSV:          $MECHANICS_DIR/time_to_peak.csv"
echo "    - Cycle Recovery CSV:        $MECHANICS_DIR/cycle_recovery_metrics.csv"
echo "    - Kinematics & Strain Plots: $MECHANICS_DIR/plots/"
echo "============================================================"
