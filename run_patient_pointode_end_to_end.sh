#!/usr/bin/env bash
set -Eeuo pipefail

# End-to-end ACDC raw NIfTI -> preprocessing -> independent ED->ES and
# wrapped ES->ED 3D PointODE -> anchored bidirectional merge -> final GIF/QC.
#
# Usage:
#   ./run_patient_pointode_end_to_end.sh [RAW_4D_NIFTI] [RUN_DIR]
#
# Common overrides:
#   LABEL_DIR=/workspace/my_labels NUM_POINTS=8192 EPOCHES=500 \
#   LAMBDA_DENSE_NCC=0.10 LAMBDA_ENDPOINT=0.20 \
#     ./run_patient_pointode_end_to_end.sh /path/patient106_4d.nii.gz /path/run

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NODEO_REPO="${NODEO_REPO:-$SCRIPT_DIR}"
RAW_NII="${1:-/workspace/ACDC/database/testing/patient106/patient106_4d.nii.gz}"
RUN_DIR="${2:-/workspace/NODEO_runs/patient106}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DEVICE="${DEVICE:-cuda:0}"
LABEL_DIR="${LABEL_DIR:-$(dirname "$RAW_NII")}"

NUM_POINTS="${NUM_POINTS:-8192}"
EPOCHES="${EPOCHES:-300}"
LEARNING_RATE="${LEARNING_RATE:-0.001}"
STEP_SIZE="${STEP_SIZE:-1.0}"
VELOCITY_SCALE="${VELOCITY_SCALE:-0.10}"
CHAMFER_CHUNK_SIZE="${CHAMFER_CHUNK_SIZE:-1024}"
LAMBDA_DENSE_NCC="${LAMBDA_DENSE_NCC:-0.30}"
LAMBDA_ENDPOINT="${LAMBDA_ENDPOINT:-0.20}"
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
LR_SCHEDULER_PATIENCE="${LR_SCHEDULER_PATIENCE:-40}"
LR_SCHEDULER_FACTOR="${LR_SCHEDULER_FACTOR:-0.5}"
LR_SCHEDULER_THRESHOLD="${LR_SCHEDULER_THRESHOLD:-1e-5}"
MIN_LEARNING_RATE="${MIN_LEARNING_RATE:-0.00005}"
EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-250}"
ENABLE_GAUSSIAN="${ENABLE_GAUSSIAN:-0}"
INSTALL_DEPS="${INSTALL_DEPS:-0}"
SKIP_PREVIEWS="${SKIP_PREVIEWS:-0}"
REGISTRATION_MODE="${REGISTRATION_MODE:-bidirectional}"
LABELLED_SLICES_ONLY="${LABELLED_SLICES_ONLY:-1}"
RUN_MECHANICS="${RUN_MECHANICS:-1}"
LAMBDA_CYCLE_CLOSURE="${LAMBDA_CYCLE_CLOSURE:-0.10}"
MECHANICS_LABEL_PATH="${MECHANICS_LABEL_PATH:-}"

read -r -a CARDIAC_EDGE_LABEL_ARGS <<< "$CARDIAC_EDGE_LABELS"
read -r -a CARDIAC_EDGE_WEIGHT_ARGS <<< "$CARDIAC_EDGE_CLASS_WEIGHTS"
read -r -a CLASS_BOUNDARY_LABEL_ARGS <<< "$CLASS_BOUNDARY_LABELS"
read -r -a CLASS_BOUNDARY_WEIGHT_ARGS <<< "$CLASS_BOUNDARY_WEIGHTS"

PATIENT_ID="$(basename "$RAW_NII")"
PATIENT_ID="${PATIENT_ID%_4d.nii.gz}"
PREPROCESS_DIR="$RUN_DIR/preprocessed"
PREVIEW_DIR="$RUN_DIR/previews"
PREPROCESS_GIF_DIR="$RUN_DIR/preprocess_gifs"
RESULT_DIR="$RUN_DIR/results"
SEQUENCE_NPZ="$PREPROCESS_DIR/${PATIENT_ID}_sequence.npz"
ED_TO_ES_ROOT="$RESULT_DIR/ed_to_es_ablation"
ES_TO_ED_ROOT="$RESULT_DIR/es_to_ed_ablation"
MERGED_ROOT="$RESULT_DIR/bidirectional_merged"
if [[ "$REGISTRATION_MODE" == "bidirectional" ]]; then
  PATIENT_RESULT_DIR="$MERGED_ROOT/$PATIENT_ID"
else
  PATIENT_RESULT_DIR="$RESULT_DIR/$PATIENT_ID"
fi
REGISTRATION_LOG="$RUN_DIR/${PATIENT_ID}_${REGISTRATION_MODE}.log"

if [[ ! -f "$RAW_NII" ]]; then
  echo "ERROR: raw NIfTI not found: $RAW_NII" >&2
  exit 1
fi
if [[ ! -f "$NODEO_REPO/PointCloudSequentialRegistration.py" ]]; then
  echo "ERROR: NODEO repo not found or incomplete: $NODEO_REPO" >&2
  exit 1
fi

mkdir -p "$PREPROCESS_DIR" "$PREVIEW_DIR" "$PREPROCESS_GIF_DIR" "$RESULT_DIR"
cd "$NODEO_REPO"
export MPLBACKEND=Agg

echo "=== Configuration ==="
echo "Repo:          $NODEO_REPO"
echo "Raw NIfTI:     $RAW_NII"
echo "Patient:       $PATIENT_ID"
echo "Run directory: $RUN_DIR"
echo "Device:        $DEVICE"
echo "Model points:  $NUM_POINTS"
echo "Epochs:        $EPOCHES"
echo "Mode:          $REGISTRATION_MODE"
echo "Dense NCC:     $LAMBDA_DENSE_NCC (scales 1,2,4; window $NCC_WINDOW)"
echo "Endpoint loss: $LAMBDA_ENDPOINT"
echo "Cardiac edge:  $LAMBDA_CARDIAC_EDGE_NCC (ED ROI dilation $CARDIAC_ROI_DILATION)"
echo "Edge classes:  $CARDIAC_EDGE_LABELS (weights $CARDIAC_EDGE_CLASS_WEIGHTS)"
echo "Boundary samp: $CLASS_BOUNDARY_SAMPLING (fraction $CLASS_BOUNDARY_FRACTION; weights $CLASS_BOUNDARY_WEIGHTS)"
echo "LR scheduler:  $LR_SCHEDULER (factor $LR_SCHEDULER_FACTOR; patience $LR_SCHEDULER_PATIENCE; min $MIN_LEARNING_RATE)"
echo "Gaussian post: $ENABLE_GAUSSIAN"
echo "Label slices:  source-labelled only=$LABELLED_SLICES_ONLY"
echo "4D mechanics:  $RUN_MECHANICS (cycle closure weight $LAMBDA_CYCLE_CLOSURE)"

if [[ "$INSTALL_DEPS" == "1" ]]; then
  echo "=== Installing Python dependencies ==="
  "$PYTHON_BIN" -m pip install -r requirements.txt
fi

echo "=== Checking CUDA ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
fi
"$PYTHON_BIN" - "$DEVICE" <<'PY'
import sys
import torch

device = sys.argv[1]
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if device.startswith("cuda"):
    if not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA device requested but CUDA is unavailable in PyTorch.")
    index = int(device.split(":", 1)[1]) if ":" in device else 0
    props = torch.cuda.get_device_properties(index)
    print("GPU:", props.name)
    print("VRAM: %.2f GB" % (props.total_memory / 1024 ** 3))
PY

INFO_PATH="$(dirname "$RAW_NII")/Info.cfg"
if [[ -f "$INFO_PATH" ]]; then
  echo "=== ACDC Info.cfg ==="
  cat "$INFO_PATH"
else
  echo "WARNING: Info.cfg not found; the script will start from frame 0." >&2
fi

mapfile -d '' DISCOVERED_LABELS < <(
  find "$LABEL_DIR" -maxdepth 1 -type f \
    \( -name "${PATIENT_ID}_frame*_gt.nii.gz" -o -name "${PATIENT_ID}_frame*_gt.nii" \) \
    -print0 | sort -z
)

PREPROCESS_ARGS=(
  --single_file "$RAW_NII"
  --output_dir "$PREPROCESS_DIR"
  --preview_dir "$PREVIEW_DIR"
  --preview_frames 6
  --roi_labels 1 2 3
  --roi_margin 8
  --target_xy_spacing 1.8 1.8
)

if (( ${#DISCOVERED_LABELS[@]} > 0 )); then
  echo "=== Found ${#DISCOVERED_LABELS[@]} label file(s) ==="
  printf '%s\n' "${DISCOVERED_LABELS[@]}"
  PREPROCESS_ARGS+=(--roi_source labels --label_paths "${DISCOVERED_LABELS[@]}")
else
  echo "WARNING: no ${PATIENT_ID}_frame*_gt.nii[.gz] files found in $LABEL_DIR" >&2
  echo "WARNING: registration will run, but label propagation/Gaussian label GIFs cannot be produced." >&2
  PREPROCESS_ARGS+=(--roi_source foreground)
fi

echo "=== Preprocessing raw 4D sequence ==="
"$PYTHON_BIN" PreprocessACDCSequence.py "${PREPROCESS_ARGS[@]}"

if [[ ! -f "$SEQUENCE_NPZ" ]]; then
  echo "ERROR: preprocessing did not create: $SEQUENCE_NPZ" >&2
  exit 1
fi

read -r FRAME_COUNT ED_INDEX ES_INDEX CYCLE_TARGET_INDEX LABEL_COUNT ED_HAS_LABEL ES_HAS_LABEL < <(
  "$PYTHON_BIN" - "$SEQUENCE_NPZ" <<'PY'
import sys
import numpy as np

with np.load(sys.argv[1], allow_pickle=False) as data:
    frame_count = int(data["sequence"].shape[0])
    ed = int(data["ed_frame_index0"]) if "ed_frame_index0" in data else -1
    es = int(data["es_frame_index0"]) if "es_frame_index0" in data else -1
    source = ed if 0 <= ed < frame_count else 0
    target = (source - 1) % frame_count
    available = np.asarray(data["label_available"], dtype=bool)
    ed_has_label = int(0 <= ed < available.size and available[ed])
    es_has_label = int(0 <= es < available.size and available[es])
    print(frame_count, ed, es, target, int(available.sum()), ed_has_label, es_has_label)
PY
)

echo "=== Preprocessed sequence summary ==="
"$PYTHON_BIN" - "$SEQUENCE_NPZ" <<'PY'
import sys
import numpy as np

with np.load(sys.argv[1], allow_pickle=False) as data:
    print("Sequence:", data["sequence"].shape)
    print("Voxel spacing:", data["voxel_spacing"].tolist())
    print("ROI:", data["roi_start"].tolist(), data["roi_stop"].tolist())
    print("ED index (0-based):", int(data["ed_frame_index0"]))
    print("ES index (0-based):", int(data["es_frame_index0"]))
    print("Label frames:", np.flatnonzero(data["label_available"]).tolist())
PY

if [[ "$ED_HAS_LABEL" != "1" ]]; then
  echo "WARNING: the selected source frame has no label." >&2
  echo "WARNING: warped images will be produced, but propagated labels and final label GIFs will be skipped." >&2
fi

if [[ "$SKIP_PREVIEWS" != "1" ]]; then
  echo "=== Rendering pre-registration previews ==="
  "$PYTHON_BIN" VisualizePreprocessedSequence4D.py \
    --sequence_npz "$SEQUENCE_NPZ" \
    --output "$PREPROCESS_GIF_DIR/${PATIENT_ID}_preprocessed_4d.gif" \
    --duration 0.25

  "$PYTHON_BIN" VisualizePointCloudSequence4D.py \
    --sequence_npz "$SEQUENCE_NPZ" \
    --output "$PREPROCESS_GIF_DIR/${PATIENT_ID}_pointcloud_before_registration.gif" \
    --registration_dim 3 \
    --num_points 4096 \
    --point_sampling gradient \
    --point_size 2.5 \
    --point_alpha 0.72 \
    --duration 0.25
fi

COMMON_REGISTRATION_ARGS=(
  --sequence_patterns "$SEQUENCE_NPZ"
  --patient_ids "$PATIENT_ID"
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
  --print_every 10
  --dense_field_mode gaussian
  --dense_interpolation_neighbors 8
  --no_gaussian_correction
  --gaussian_sigma_scale 1.25
  --gaussian_neighbors 12
  --topology_homology_dimensions 0 1
  --topology_max_points 256
  --topology_min_persistence 0.02
  --topology_drift_scale 0.10
  --topology_boundary_radius 3
  --final_gif_slice_axis z
  --final_gif_duration 0.35
  --final_pointcloud_gif_sampling dense
  --final_pointcloud_gif_num_points 0
  --final_pointcloud_gif_point_size 0.45
  --final_pointcloud_gif_point_alpha 0.60
)
if [[ "$CLASS_BOUNDARY_SAMPLING" == "1" ]]; then
  COMMON_REGISTRATION_ARGS+=(--class_boundary_sampling)
fi
if [[ "$LABELLED_SLICES_ONLY" == "1" ]]; then
  COMMON_REGISTRATION_ARGS+=(--labelled_slices_only)
fi

if [[ "$REGISTRATION_MODE" == "bidirectional" ]]; then
  if (( ED_INDEX < 0 || ED_INDEX >= FRAME_COUNT || ES_INDEX < 0 || ES_INDEX >= FRAME_COUNT )); then
    echo "ERROR: bidirectional mode requires valid ED and ES indices in Info.cfg." >&2
    exit 1
  fi
  if [[ "$ED_HAS_LABEL" != "1" || "$ES_HAS_LABEL" != "1" ]]; then
    echo "ERROR: bidirectional merge requires both ED and ES ground-truth labels." >&2
    exit 1
  fi

  mkdir -p "$ED_TO_ES_ROOT" "$ES_TO_ED_ROOT" "$MERGED_ROOT"
  echo "=== Running ED -> ES PointODE ==="
  "$PYTHON_BIN" PointCloudSequentialRegistration.py \
    "${COMMON_REGISTRATION_ARGS[@]}" \
    --savepath "$ED_TO_ES_ROOT" \
    --source_frame ed \
    --target_frame es \
    --sequence_to_target \
    --no_final_gif \
    --no_final_pointcloud_gif \
    2>&1 | tee "$RUN_DIR/${PATIENT_ID}_ed_to_es.log"

  echo "=== Running wrapped ES -> ED PointODE ==="
  "$PYTHON_BIN" PointCloudSequentialRegistration.py \
    "${COMMON_REGISTRATION_ARGS[@]}" \
    --savepath "$ES_TO_ED_ROOT" \
    --source_frame es \
    --target_frame ed \
    --sequence_to_target \
    --wrap_to_target \
    --no_final_gif \
    --no_final_pointcloud_gif \
    2>&1 | tee "$RUN_DIR/${PATIENT_ID}_es_to_ed.log"

  echo "=== Merging the two anchored cardiac arcs ==="
  MERGE_GAUSSIAN_ARGS=()
  if [[ "$ENABLE_GAUSSIAN" != "1" ]]; then
    MERGE_GAUSSIAN_ARGS+=(--no_gaussian_splatting)
  fi
  "$PYTHON_BIN" MergeBidirectionalPointCloudResults.py \
    --sequence_npz "$SEQUENCE_NPZ" \
    --ed_to_es_dir "$ED_TO_ES_ROOT/$PATIENT_ID" \
    --es_to_ed_dir "$ES_TO_ED_ROOT/$PATIENT_ID" \
    --output_dir "$PATIENT_RESULT_DIR" \
    --slice_axis z \
    --gif_duration 0.35 \
    "${MERGE_GAUSSIAN_ARGS[@]}" \
    2>&1 | tee "$REGISTRATION_LOG"
elif [[ "$REGISTRATION_MODE" == "full_cycle" ]]; then
  SEQUENCE_ARGS=()
  if (( ED_INDEX >= 0 && ED_INDEX < FRAME_COUNT )); then
    SEQUENCE_ARGS=(
      --source_frame ed
      --target_frame_index "$CYCLE_TARGET_INDEX"
      --sequence_to_target
      --wrap_to_target
    )
  else
    SEQUENCE_ARGS=(
      --source_frame first
      --target_frame_index "$CYCLE_TARGET_INDEX"
      --sequence_to_target
    )
  fi
  echo "=== Running one material trajectory ED -> ES -> ED ==="
  "$PYTHON_BIN" PointCloudSequentialRegistration.py \
    "${COMMON_REGISTRATION_ARGS[@]}" \
    --savepath "$RESULT_DIR" \
    --close_cycle \
    --lambda_cycle_closure "$LAMBDA_CYCLE_CLOSURE" \
    "${SEQUENCE_ARGS[@]}" \
    2>&1 | tee "$REGISTRATION_LOG"
else
  echo "ERROR: REGISTRATION_MODE must be bidirectional or full_cycle, got $REGISTRATION_MODE" >&2
  exit 1
fi

if [[ "$REGISTRATION_MODE" == "full_cycle" && "$RUN_MECHANICS" == "1" ]]; then
  echo "=== Computing full-cycle RV mechanics and MYO strain ==="
  MECHANICS_ARGS=(
    --sequence_npz "$SEQUENCE_NPZ"
    --result_dir "$PATIENT_RESULT_DIR"
    --output_dir "$PATIENT_RESULT_DIR/mechanics"
    --material_neighbors 8
    --myo_neighbors 32
    --rv_neighbors 24
    --regularization 0.001
    --label_distance_sigma_mm 2.5
    --material_support_sigma_mm 5.0
  )
  if [[ -n "$MECHANICS_LABEL_PATH" ]]; then
    MECHANICS_ARGS+=(--label_path "$MECHANICS_LABEL_PATH")
  fi
  "$PYTHON_BIN" Cardiac4DMechanics.py "${MECHANICS_ARGS[@]}" \
    2>&1 | tee "$RUN_DIR/${PATIENT_ID}_mechanics.log"
fi

echo "=== Final outputs ==="
if [[ -d "$PATIENT_RESULT_DIR" ]]; then
  find "$PATIENT_RESULT_DIR" -maxdepth 1 -type f -print | sort
else
  echo "ERROR: patient result directory was not created: $PATIENT_RESULT_DIR" >&2
  exit 1
fi

echo "=== Completed ==="
echo "Registration log: $REGISTRATION_LOG"
echo "Results:          $PATIENT_RESULT_DIR"
if [[ -f "$PATIENT_RESULT_DIR/mechanics/time_to_peak.csv" ]]; then
  echo "4D mechanics:     $PATIENT_RESULT_DIR/mechanics"
fi
if [[ -f "$PATIENT_RESULT_DIR/final_labels_sequence.nii.gz" ]]; then
  echo "Final labels:     $PATIENT_RESULT_DIR/final_labels_sequence.nii.gz"
fi
if [[ -f "$PATIENT_RESULT_DIR/bidirectional_gaussian_label_propagation.gif" ]]; then
  echo "Corrected GIF:    $PATIENT_RESULT_DIR/bidirectional_gaussian_label_propagation.gif"
elif [[ -f "$PATIENT_RESULT_DIR/bidirectional_label_propagation.gif" ]]; then
  echo "Comparison GIF:   $PATIENT_RESULT_DIR/bidirectional_label_propagation.gif"
elif [[ -f "$PATIENT_RESULT_DIR/final_label_propagation.gif" ]]; then
  echo "Comparison GIF:   $PATIENT_RESULT_DIR/final_label_propagation.gif"
fi
if [[ -f "$PATIENT_RESULT_DIR/final_pointcloud_label_propagation.gif" ]]; then
  echo "Point-cloud GIF:  $PATIENT_RESULT_DIR/final_pointcloud_label_propagation.gif"
fi
