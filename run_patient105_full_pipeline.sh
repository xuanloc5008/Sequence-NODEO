#!/usr/bin/env bash
# =============================================================================
#  run_patient105_full_pipeline.sh
#  Full end-to-end pipeline: raw 4D NIfTI → Mechanics CSV + GIFs
#
#  Steps:
#   1. Preprocess raw 4D NIfTI → sequence NPZ
#   2. PointODE ED→ES registration
#   3. PointODE ES→ED registration (wrapped)
#   4. Bidirectional merge + Gaussian topology correction
#   5. ComputeCardiacMechanics → RV mechanics, MYO strain, TTP, recovery
#
#  Usage:
#    ./run_patient105_full_pipeline.sh
#
#  Override any variable by prefixing, e.g.:
#    DEVICE=cpu EPOCHES=100 ./run_patient105_full_pipeline.sh
# =============================================================================
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NODEO_REPO="${NODEO_REPO:-$SCRIPT_DIR}"

# ── Paths ───────────────────────────────────────────────────────────────────
PATIENT_ID="patient105"
PATIENT_DATA_DIR="/Volumes/Transcend/ACDC/database/testing/${PATIENT_ID}"
RAW_NII="${PATIENT_DATA_DIR}/${PATIENT_ID}_4d.nii.gz"
LABEL_DIR="$PATIENT_DATA_DIR"

RUN_DIR="${RUN_DIR:-/Volumes/Transcend/NODEO_runs/${PATIENT_ID}}"

# ── Python & compute ─────────────────────────────────────────────────────────
PYTHON_BIN="${PYTHON_BIN:-python3}"
DEVICE="${DEVICE:-cpu}"          # change to cuda:0 if GPU available

# ── PointODE hyperparameters ──────────────────────────────────────────────────
NUM_POINTS="${NUM_POINTS:-8192}"
EPOCHES="${EPOCHES:-300}"
LEARNING_RATE="${LEARNING_RATE:-0.001}"
STEP_SIZE="${STEP_SIZE:-1.0}"
VELOCITY_SCALE="${VELOCITY_SCALE:-0.10}"
CHAMFER_CHUNK_SIZE="${CHAMFER_CHUNK_SIZE:-1024}"
LAMBDA_DENSE_NCC="${LAMBDA_DENSE_NCC:-0.10}"
LAMBDA_ENDPOINT="${LAMBDA_ENDPOINT:-0.20}"
LAMBDA_CARDIAC_EDGE_NCC="${LAMBDA_CARDIAC_EDGE_NCC:-0.10}"
NCC_WINDOW="${NCC_WINDOW:-5}"
DENSE_SPLAT_SIGMA="${DENSE_SPLAT_SIGMA:-1.5}"
CARDIAC_ROI_DILATION="${CARDIAC_ROI_DILATION:-8}"
CARDIAC_ROI_SOFT_SIGMA="${CARDIAC_ROI_SOFT_SIGMA:-1.5}"
EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-160}"
LR_SCHEDULER="${LR_SCHEDULER:-plateau}"
LR_SCHEDULER_PATIENCE="${LR_SCHEDULER_PATIENCE:-40}"
LR_SCHEDULER_FACTOR="${LR_SCHEDULER_FACTOR:-0.5}"
LR_SCHEDULER_THRESHOLD="${LR_SCHEDULER_THRESHOLD:-1e-5}"
MIN_LEARNING_RATE="${MIN_LEARNING_RATE:-0.00005}"

# ── Mechanics hyperparameters ─────────────────────────────────────────────────
N_CIRC_SECTORS="${N_CIRC_SECTORS:-6}"    # MYO circumferential sectors
N_LONG_LEVELS="${N_LONG_LEVELS:-3}"      # MYO longitudinal levels (apex/mid/base)
SIGMA_MM="${SIGMA_MM:-5.0}"             # point confidence decay radius

# ── Derived paths ─────────────────────────────────────────────────────────────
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

# =============================================================================
echo "============================================================"
echo "  NODEO Full Pipeline — $PATIENT_ID"
echo "============================================================"
echo "  Data:       $PATIENT_DATA_DIR"
echo "  Run dir:    $RUN_DIR"
echo "  Device:     $DEVICE"
echo "  Points:     $NUM_POINTS   Epochs: $EPOCHES"
echo "  MYO sectors: ${N_CIRC_SECTORS} circ × ${N_LONG_LEVELS} long"
echo "============================================================"

# Validate
[[ -f "$RAW_NII" ]] || { echo "ERROR: $RAW_NII not found" >&2; exit 1; }
[[ -f "$NODEO_REPO/PointCloudSequentialRegistration.py" ]] || \
    { echo "ERROR: NODEO repo not found: $NODEO_REPO" >&2; exit 1; }

mkdir -p "$PREPROCESS_DIR" "$PREVIEW_DIR" "$PREPROCESS_GIF_DIR" \
         "$RESULT_DIR" "$ED_TO_ES_ROOT" "$ES_TO_ED_ROOT" "$MERGED_ROOT" \
         "$MECHANICS_DIR"
cd "$NODEO_REPO"
export MPLBACKEND=Agg

# =============================================================================
# STEP 1 — Preprocess
# =============================================================================
echo ""
echo ">>> STEP 1/5: Preprocessing $RAW_NII"

# Discover ground-truth label files
mapfile -d '' DISCOVERED_LABELS < <(
  find "$LABEL_DIR" -maxdepth 1 -type f \
    \( -name "${PATIENT_ID}_frame*_gt.nii.gz" -o -name "${PATIENT_ID}_frame*_gt.nii" \) \
    -print0 | sort -z
)

PREPROCESS_ARGS=(
  --single_file "$RAW_NII"
  --output_dir  "$PREPROCESS_DIR"
  --preview_dir "$PREVIEW_DIR"
  --preview_frames 6
  --roi_labels  1 2 3
  --roi_margin  8
  --target_xy_spacing 1.8 1.8
)

if (( ${#DISCOVERED_LABELS[@]} > 0 )); then
  echo "    Found ${#DISCOVERED_LABELS[@]} label file(s):"
  printf '      %s\n' "${DISCOVERED_LABELS[@]}"
  PREPROCESS_ARGS+=(--roi_source labels --label_paths "${DISCOVERED_LABELS[@]}")
else
  echo "    WARNING: no label files found — using foreground ROI" >&2
  PREPROCESS_ARGS+=(--roi_source foreground)
fi

"$PYTHON_BIN" PreprocessACDCSequence.py "${PREPROCESS_ARGS[@]}"
[[ -f "$SEQUENCE_NPZ" ]] || { echo "ERROR: preprocessing failed ($SEQUENCE_NPZ missing)" >&2; exit 1; }

# Read frame metadata
read -r FRAME_COUNT ED_INDEX ES_INDEX ED_HAS_LABEL ES_HAS_LABEL < <(
  "$PYTHON_BIN" - "$SEQUENCE_NPZ" <<'PY'
import sys, numpy as np
with np.load(sys.argv[1], allow_pickle=False) as d:
    T    = int(d["sequence"].shape[0])
    ed   = int(d["ed_frame_index0"]) if "ed_frame_index0" in d else -1
    es   = int(d["es_frame_index0"]) if "es_frame_index0" in d else -1
    avail = np.asarray(d["label_available"], dtype=bool)
    ed_lbl = int(0 <= ed < avail.size and avail[ed])
    es_lbl = int(0 <= es < avail.size and avail[es])
    print(T, ed, es, ed_lbl, es_lbl)
PY
)

echo "    Frames: $FRAME_COUNT  |  ED frame: $ED_INDEX  |  ES frame: $ES_INDEX"
echo "    ED label: $ED_HAS_LABEL  |  ES label: $ES_HAS_LABEL"

if [[ "$ED_HAS_LABEL" != "1" || "$ES_HAS_LABEL" != "1" ]]; then
  echo "ERROR: bidirectional mode requires both ED and ES ground-truth labels." >&2
  exit 1
fi

# =============================================================================
# STEP 2 — PointODE ED → ES
# =============================================================================
echo ""
echo ">>> STEP 2/5: PointODE registration ED → ES"

COMMON_ARGS=(
  --sequence_patterns "$SEQUENCE_NPZ"
  --patient_ids       "$PATIENT_ID"
  --device            "$DEVICE"
  --registration_dim  3
  --point_sampling    gradient
  --num_points        "$NUM_POINTS"
  --class_boundary_labels   1 2 3
  --class_boundary_fraction 0.75
  --class_boundary_weights  1 1 1
  --class_boundary_sampling
  --point_hidden_channels   64
  --point_coarse_channels   96
  --point_coarse_points     1024
  --point_neighbors         16
  --point_ode_iterations    4
  --point_smoothing_passes  1
  --steps_per_interval      4
  --ode_solver              Euler
  --STEP_SIZE               "$STEP_SIZE"
  --velocity_scale          "$VELOCITY_SCALE"
  --epoches                 "$EPOCHES"
  --lr                      "$LEARNING_RATE"
  --lr_scheduler            "$LR_SCHEDULER"
  --lr_scheduler_factor     "$LR_SCHEDULER_FACTOR"
  --lr_scheduler_patience   "$LR_SCHEDULER_PATIENCE"
  --lr_scheduler_threshold  "$LR_SCHEDULER_THRESHOLD"
  --min_learning_rate       "$MIN_LEARNING_RATE"
  --chamfer_chunk_size      "$CHAMFER_CHUNK_SIZE"
  --lambda_feature          0.10
  --lambda_dense_ncc        "$LAMBDA_DENSE_NCC"
  --lambda_endpoint         "$LAMBDA_ENDPOINT"
  --lambda_cardiac_edge_ncc "$LAMBDA_CARDIAC_EDGE_NCC"
  --cardiac_edge_labels     1 2 3
  --cardiac_edge_class_weights 2 1 1
  --ncc_scales              1 2 4
  --ncc_window              "$NCC_WINDOW"
  --dense_splat_sigma       "$DENSE_SPLAT_SIGMA"
  --cardiac_roi_dilation    "$CARDIAC_ROI_DILATION"
  --cardiac_roi_soft_sigma  "$CARDIAC_ROI_SOFT_SIGMA"
  --lambda_smooth           0.20
  --lambda_rigid            0.05
  --lambda_acceleration     0.05
  --lambda_v                0.0001
  --grad_clip               1.0
  --early_stopping_patience "$EARLY_STOPPING_PATIENCE"
  --early_stopping_delta    1e-6
  --print_every             10
  --dense_field_mode        gaussian
  --dense_interpolation_neighbors 8
  --no_gaussian_correction
  --gaussian_sigma_scale    1.25
  --gaussian_neighbors      12
  --topology_homology_dimensions 0 1
  --topology_max_points     256
  --topology_min_persistence 0.02
  --topology_drift_scale    0.10
  --topology_boundary_radius 3
  --labelled_slices_only
  --final_gif_slice_axis    z
  --final_gif_duration      0.35
  --no_final_gif
  --no_final_pointcloud_gif
)

"$PYTHON_BIN" PointCloudSequentialRegistration.py \
  "${COMMON_ARGS[@]}" \
  --savepath       "$ED_TO_ES_ROOT" \
  --source_frame   ed \
  --target_frame   es \
  --sequence_to_target \
  2>&1 | tee "$RUN_DIR/${PATIENT_ID}_ed_to_es.log"

# =============================================================================
# STEP 3 — PointODE ES → ED (wrapped)
# =============================================================================
echo ""
echo ">>> STEP 3/5: PointODE registration ES → ED (wrapped)"

"$PYTHON_BIN" PointCloudSequentialRegistration.py \
  "${COMMON_ARGS[@]}" \
  --savepath       "$ES_TO_ED_ROOT" \
  --source_frame   es \
  --target_frame   ed \
  --sequence_to_target \
  --wrap_to_target \
  2>&1 | tee "$RUN_DIR/${PATIENT_ID}_es_to_ed.log"

# =============================================================================
# STEP 4 — Bidirectional merge + topology correction
# =============================================================================
echo ""
echo ">>> STEP 4/5: Bidirectional merge + Gaussian topology correction"

"$PYTHON_BIN" MergeBidirectionalPointCloudResults.py \
  --sequence_npz   "$SEQUENCE_NPZ" \
  --ed_to_es_dir   "$ED_TO_ES_ROOT/$PATIENT_ID" \
  --es_to_ed_dir   "$ES_TO_ED_ROOT/$PATIENT_ID" \
  --output_dir     "$PATIENT_RESULT_DIR" \
  --slice_axis     z \
  --gif_duration   0.35 \
  2>&1 | tee "$RUN_DIR/${PATIENT_ID}_merge.log"

echo "=== Applying Sector Area Correction ==="
"$PYTHON_BIN" SectorCorrectNODEOLabels.py \
  --input "$PATIENT_RESULT_DIR/final_labels_sequence.nii.gz" \
  --output_dir "$PATIENT_RESULT_DIR" \
  --output_name "final_labels_sequence_sector_corrected.nii.gz" \
  --rv_deformation_dir "$ED_TO_ES_ROOT/$PATIENT_ID" \
  --save_gif \
  2>&1 | tee "$RUN_DIR/${PATIENT_ID}_sector_correction.log"

cp "$PATIENT_RESULT_DIR/final_labels_sequence_sector_corrected.nii.gz" \
   "$PATIENT_RESULT_DIR/final_labels_sequence.nii.gz"

echo "    Merge outputs:"
find "$PATIENT_RESULT_DIR" -maxdepth 1 -type f | sort | sed 's/^/      /'

# =============================================================================
# STEP 5 — Cardiac Mechanics
# =============================================================================
echo ""
echo ">>> STEP 5/5: Cardiac mechanics (RV mechanics + MYO strain + TTP + cycle recovery)"

"$PYTHON_BIN" ComputeCardiacMechanics.py \
  --sequence_npz    "$SEQUENCE_NPZ" \
  --merge_dir       "$PATIENT_RESULT_DIR" \
  --trajectory_dir  "$ED_TO_ES_ROOT/$PATIENT_ID" \
  --df_dir          "$ED_TO_ES_ROOT/$PATIENT_ID" \
  --output_dir      "$MECHANICS_DIR" \
  --n_circ_sectors  "$N_CIRC_SECTORS" \
  --n_long_levels   "$N_LONG_LEVELS" \
  --sigma_mm        "$SIGMA_MM" \
  2>&1 | tee "$RUN_DIR/${PATIENT_ID}_mechanics.log"

# =============================================================================
echo ""
echo "============================================================"
echo "  Pipeline COMPLETE — $PATIENT_ID"
echo "============================================================"
echo ""
echo "  Preprocessed NPZ:   $SEQUENCE_NPZ"
echo "  ED→ES results:      $ED_TO_ES_ROOT/$PATIENT_ID"
echo "  ES→ED results:      $ES_TO_ED_ROOT/$PATIENT_ID"
echo "  Merged labels:      $PATIENT_RESULT_DIR"
echo "  Mechanics outputs:  $MECHANICS_DIR"
echo ""
echo "  Key output files:"
for f in \
    "$PATIENT_RESULT_DIR/final_labels_sequence.nii.gz" \
    "$PATIENT_RESULT_DIR/bidirectional_label_propagation.gif" \
    "$MECHANICS_DIR/rv_regional_mechanics.csv" \
    "$MECHANICS_DIR/myo_sector_strain.csv" \
    "$MECHANICS_DIR/time_to_peak.csv" \
    "$MECHANICS_DIR/cycle_recovery_metrics.csv" \
    "$MECHANICS_DIR/mechanics_uncertainty.csv"; do
  if [[ -f "$f" ]]; then
    echo "    ✓ $f"
  else
    echo "    ✗ $f  (not created)"
  fi
done
echo "============================================================"
