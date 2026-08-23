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
EPOCHES="${EPOCHES:-800}"
LEARNING_RATE="${LEARNING_RATE:-0.001}"
STEP_SIZE="${STEP_SIZE:-1.0}"
VELOCITY_SCALE="${VELOCITY_SCALE:-0.10}"
CHAMFER_CHUNK_SIZE="${CHAMFER_CHUNK_SIZE:-1024}"
LAMBDA_DENSE_NCC="${LAMBDA_DENSE_NCC:-0.30}"
LAMBDA_ENDPOINT="${LAMBDA_ENDPOINT:-0.10}"
LAMBDA_CARDIAC_EDGE_NCC="${LAMBDA_CARDIAC_EDGE_NCC:-0.20}"
NCC_WINDOW="${NCC_WINDOW:-5}"
DENSE_SPLAT_SIGMA="${DENSE_SPLAT_SIGMA:-1.5}"
CARDIAC_ROI_DILATION="${CARDIAC_ROI_DILATION:-8}"
CARDIAC_ROI_SOFT_SIGMA="${CARDIAC_ROI_SOFT_SIGMA:-1.5}"
CARDIAC_EDGE_LABELS="${CARDIAC_EDGE_LABELS:-1 2 3}"
CARDIAC_EDGE_CLASS_WEIGHTS="${CARDIAC_EDGE_CLASS_WEIGHTS:-2 1 1}"
CLASS_BOUNDARY_SAMPLING="${CLASS_BOUNDARY_SAMPLING:-1}"
CLASS_BOUNDARY_LABELS="${CLASS_BOUNDARY_LABELS:-1 2 3}"
CLASS_BOUNDARY_FRACTION="${CLASS_BOUNDARY_FRACTION:-0.75}"
CLASS_BOUNDARY_WEIGHTS="${CLASS_BOUNDARY_WEIGHTS:-1 1 1}"
LR_SCHEDULER="${LR_SCHEDULER:-plateau}"
LR_SCHEDULER_PATIENCE="${LR_SCHEDULER_PATIENCE:-60}"
LR_SCHEDULER_FACTOR="${LR_SCHEDULER_FACTOR:-0.5}"
LR_SCHEDULER_THRESHOLD="${LR_SCHEDULER_THRESHOLD:-1e-5}"
MIN_LEARNING_RATE="${MIN_LEARNING_RATE:-0.00005}"
EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-200}"
N_CIRC_SECTORS="${N_CIRC_SECTORS:-6}"
N_LONG_LEVELS="${N_LONG_LEVELS:-3}"
SIGMA_MM="${SIGMA_MM:-5.0}"

read -r -a CARDIAC_EDGE_LABEL_ARGS <<< "$CARDIAC_EDGE_LABELS"
read -r -a CARDIAC_EDGE_WEIGHT_ARGS <<< "$CARDIAC_EDGE_CLASS_WEIGHTS"
read -r -a CLASS_BOUNDARY_LABEL_ARGS <<< "$CLASS_BOUNDARY_LABELS"
read -r -a CLASS_BOUNDARY_WEIGHT_ARGS <<< "$CLASS_BOUNDARY_WEIGHTS"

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
COMMON_REG_ARGS=(
  --device "$DEVICE"
  --registration_dim 3
  --point_sampling gradient
  --num_points "$NUM_POINTS"
  --class_boundary_labels "${CLASS_BOUNDARY_LABEL_ARGS[@]}"
  --class_boundary_fraction "$CLASS_BOUNDARY_FRACTION"
  --class_boundary_weights "${CLASS_BOUNDARY_WEIGHT_ARGS[@]}"
  --point_hidden_channels 64
  --point_coarse_channels 96
  --point_coarse_points 1024
  --point_neighbors 16
  --point_ode_iterations 4
  --point_smoothing_passes 1
  --steps_per_interval 4
  --ode_solver Euler
  --STEP_SIZE "$STEP_SIZE"
  --velocity_scale "$VELOCITY_SCALE"
  --epoches "$EPOCHES"
  --lr "$LEARNING_RATE"
  --lr_scheduler "$LR_SCHEDULER"
  --lr_scheduler_factor "$LR_SCHEDULER_FACTOR"
  --lr_scheduler_patience "$LR_SCHEDULER_PATIENCE"
  --lr_scheduler_threshold "$LR_SCHEDULER_THRESHOLD"
  --min_learning_rate "$MIN_LEARNING_RATE"
  --chamfer_chunk_size "$CHAMFER_CHUNK_SIZE"
  --lambda_feature 0.10
  --lambda_dense_ncc "$LAMBDA_DENSE_NCC"
  --lambda_endpoint "$LAMBDA_ENDPOINT"
  --lambda_cardiac_edge_ncc "$LAMBDA_CARDIAC_EDGE_NCC"
  --cardiac_edge_labels "${CARDIAC_EDGE_LABEL_ARGS[@]}"
  --cardiac_edge_class_weights "${CARDIAC_EDGE_WEIGHT_ARGS[@]}"
  --ncc_scales 1 2 4
  --ncc_window "$NCC_WINDOW"
  --dense_splat_sigma "$DENSE_SPLAT_SIGMA"
  --cardiac_roi_dilation "$CARDIAC_ROI_DILATION"
  --cardiac_roi_soft_sigma "$CARDIAC_ROI_SOFT_SIGMA"
  --lambda_smooth 0.20
  --lambda_rigid 0.05
  --lambda_acceleration 0.05
  --lambda_v 0.0001
  --grad_clip 1.0
  --early_stopping_patience "$EARLY_STOPPING_PATIENCE"
  --early_stopping_delta 1e-6
  --print_every 20
  --dense_field_mode gaussian
  --dense_interpolation_neighbors 8
  --no_gaussian_correction
  --labelled_slices_only
)
if [[ "$CLASS_BOUNDARY_SAMPLING" == "1" ]]; then
  COMMON_REG_ARGS+=(--class_boundary_sampling)
fi

"$PYTHON_BIN" PointCloudSequentialRegistration.py \
  "${COMMON_REG_ARGS[@]}" \
  --sequence_patterns "$SEQUENCE_NPZ" \
  --patient_ids "$PATIENT_ID" \
  --savepath "$ED_TO_ES_ROOT" \
  --source_frame ed \
  --target_frame es \
  --sequence_to_target \
  --no_final_gif \
  --no_final_pointcloud_gif

echo -e "\n>>> STEP 3/6: PointODE Registration ES -> ED (Backward Wrapped Arc)"
"$PYTHON_BIN" PointCloudSequentialRegistration.py \
  "${COMMON_REG_ARGS[@]}" \
  --sequence_patterns "$SEQUENCE_NPZ" \
  --patient_ids "$PATIENT_ID" \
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
