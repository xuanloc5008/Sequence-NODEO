#!/usr/bin/env bash
set -Eeuo pipefail

# Unified one-direction ACDC pipeline.
#
# Examples:
#   ./run_pointode_pipeline.sh --raw /data/patient110_4d.nii.gz --run-dir /runs/patient110 --mode full
#   ./run_pointode_pipeline.sh --raw /data/patient110_4d.nii.gz --run-dir /runs/patient110 --mode ablation
#   ./run_pointode_pipeline.sh --raw /data/patient110_4d.nii.gz --run-dir /runs/patient110 --mode ablation --scenario raw_sector

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RAW_NII=""
RUN_DIR=""
MODE="full"
SCENARIO="all"
EXISTING_RAW_RESULT=""
SEQUENCE_NPZ_OVERRIDE=""
SKIP_VISUALIZATION=0
FORCE=0

usage() {
  sed -n '3,9p' "$0" | sed 's/^# *//'
  cat <<'EOF'

Required:
  --raw PATH                Raw patient*_4d.nii.gz
  --run-dir PATH            Output directory

Modes:
  --mode preprocess         Crop/resample only
  --mode register           Preprocess if needed, then ED->ES PointODE
  --mode gaussian           Raw + Gaussian splatting
  --mode physgaussian       Raw + physics-constrained Gaussian MYO reconstruction
  --mode sector             Raw + sector correction
  --mode contour            Raw + Gaussian + sector + Gaussian contours
  --mode visualize          Rebuild GIFs for available scenarios
  --mode full               Complete final workflow (default)
  --mode ablation           Run ablation scenarios and shared evaluation

Ablation scenarios:
  --scenario all            Run all four scenarios (default)
  --scenario raw
  --scenario raw_gaussian
  --scenario raw_sector
  --scenario raw_gaussian_sector_contour

Optional:
  --raw-result DIR          Reuse an existing PointODE raw result
  --sequence-npz PATH       Reuse a preprocessed sequence NPZ
  --skip-visualization      Do not create per-slice GIFs
  --force                   Re-run outputs that already exist
EOF
}

while (($#)); do
  case "$1" in
    --raw) RAW_NII="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --scenario) SCENARIO="$2"; shift 2 ;;
    --raw-result) EXISTING_RAW_RESULT="$2"; shift 2 ;;
    --sequence-npz) SEQUENCE_NPZ_OVERRIDE="$2"; shift 2 ;;
    --skip-visualization) SKIP_VISUALIZATION=1; shift ;;
    --force) FORCE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$MODE" in
  preprocess|register|gaussian|physgaussian|sector|contour|visualize|full|ablation) ;;
  *) echo "ERROR: invalid --mode: $MODE" >&2; exit 2 ;;
esac
case "$SCENARIO" in
  all|raw|raw_gaussian|raw_sector|raw_gaussian_sector_contour) ;;
  *) echo "ERROR: invalid --scenario: $SCENARIO" >&2; exit 2 ;;
esac
if [[ -z "$RAW_NII" || -z "$RUN_DIR" ]]; then
  echo "ERROR: --raw and --run-dir are required." >&2
  usage >&2
  exit 2
fi
if [[ ! -f "$RAW_NII" ]]; then
  echo "ERROR: raw NIfTI not found: $RAW_NII" >&2
  exit 1
fi

PATIENT_ID="$(basename "$RAW_NII")"
PATIENT_ID="${PATIENT_ID%_4d.nii.gz}"
PREPROCESS_DIR="$RUN_DIR/preprocessed"
SEQUENCE_NPZ="$PREPROCESS_DIR/${PATIENT_ID}_sequence.npz"
if [[ -n "$SEQUENCE_NPZ_OVERRIDE" ]]; then
  SEQUENCE_NPZ="$SEQUENCE_NPZ_OVERRIDE"
  PREPROCESS_DIR="$(dirname "$SEQUENCE_NPZ")"
fi
RAW_RESULT_ROOT="$RUN_DIR/results/raw"
RAW_RESULT_DIR="$RAW_RESULT_ROOT/$PATIENT_ID"
ABLATION_ROOT="$RUN_DIR/results/ablation"
PHYS_GAUSSIAN_RESULT_DIR="$RUN_DIR/results/physgaussian/$PATIENT_ID"
MASK_PATH="$RAW_RESULT_DIR/labelled_slice_mask.npy"

if [[ -n "$EXISTING_RAW_RESULT" ]]; then
  RAW_RESULT_DIR="$EXISTING_RAW_RESULT"
  MASK_PATH="$RAW_RESULT_DIR/labelled_slice_mask.npy"
fi

# Best-performing patient104/105/110 settings retained as overridable presets.
DEVICE="${DEVICE:-cuda:0}"
NUM_POINTS="${NUM_POINTS:-12288}"
EPOCHES="${EPOCHES:-1200}"
LEARNING_RATE="${LEARNING_RATE:-0.001}"
VELOCITY_SCALE="${VELOCITY_SCALE:-0.10}"
LAMBDA_DENSE_NCC="${LAMBDA_DENSE_NCC:-0.10}"
LAMBDA_ENDPOINT="${LAMBDA_ENDPOINT:-0.20}"
LAMBDA_CARDIAC_EDGE_NCC="${LAMBDA_CARDIAC_EDGE_NCC:-0.10}"
ANATOMY_GAUSSIAN_SIGMA="${ANATOMY_GAUSSIAN_SIGMA:-0.8}"
RV_MYO_MIN_CONTACT_PIXELS="${RV_MYO_MIN_CONTACT_PIXELS:-12}"
VIS_DURATION="${VIS_DURATION:-0.35}"
PHYS_GAUSSIAN_EPOCHS="${PHYS_GAUSSIAN_EPOCHS:-5000}"
PHYS_GAUSSIAN_MAX_MINUTES="${PHYS_GAUSSIAN_MAX_MINUTES:-60}"
PHYS_GAUSSIAN_COUNT="${PHYS_GAUSSIAN_COUNT:-1024}"
PHYS_GAUSSIAN_RECON_POINTS="${PHYS_GAUSSIAN_RECON_POINTS:-2048}"
PHYS_GAUSSIAN_PHYSICS_POINTS="${PHYS_GAUSSIAN_PHYSICS_POINTS:-2048}"

cd "$SCRIPT_DIR"
mkdir -p "$PREPROCESS_DIR" "$RUN_DIR/results" "$ABLATION_ROOT"
export MPLBACKEND=Agg

run_preprocess() {
  if [[ -n "$SEQUENCE_NPZ_OVERRIDE" && -f "$SEQUENCE_NPZ" ]]; then
    echo "=== Preprocess: using explicit $SEQUENCE_NPZ ==="
    return
  fi
  if [[ -f "$SEQUENCE_NPZ" && "$FORCE" != "1" ]]; then
    echo "=== Preprocess: reusing $SEQUENCE_NPZ ==="
    return
  fi
  echo "=== Preprocess $PATIENT_ID ==="
  "$PYTHON_BIN" PreprocessACDCSequence.py \
    --single_file "$RAW_NII" \
    --output_dir "$PREPROCESS_DIR" \
    --preview_dir "$RUN_DIR/preprocess_preview" \
    --preview_frames 6 \
    --roi_source labels \
    --roi_labels 1 2 3 \
    --roi_margin 8 \
    --target_xy_spacing 1.8 1.8
}

ensure_preprocess() {
  [[ -f "$SEQUENCE_NPZ" ]] || run_preprocess
  [[ -f "$SEQUENCE_NPZ" ]] || { echo "ERROR: missing $SEQUENCE_NPZ" >&2; exit 1; }
}

run_registration() {
  ensure_preprocess
  if [[ -n "$EXISTING_RAW_RESULT" ]]; then
    echo "=== Registration: reusing $RAW_RESULT_DIR ==="
    return
  fi
  if [[ -f "$RAW_RESULT_DIR/warped_labels_sequence.nii.gz" && "$FORCE" != "1" ]]; then
    echo "=== Registration: reusing $RAW_RESULT_DIR ==="
    return
  fi
  echo "=== ED -> ES PointODE registration ==="
  "$PYTHON_BIN" PointCloudSequentialRegistration.py \
    --sequence_patterns "$SEQUENCE_NPZ" \
    --patient_ids "$PATIENT_ID" \
    --savepath "$RAW_RESULT_ROOT" \
    --device "$DEVICE" \
    --source_frame ed \
    --target_frame es \
    --sequence_to_target \
    --registration_dim 3 \
    --point_sampling gradient \
    --num_points "$NUM_POINTS" \
    --class_boundary_sampling \
    --class_boundary_labels 1 2 3 \
    --class_boundary_fraction 0.75 \
    --class_boundary_weights 1 1 1 \
    --point_hidden_channels 64 \
    --point_coarse_channels 96 \
    --point_coarse_points 1024 \
    --point_neighbors 16 \
    --point_ode_iterations 4 \
    --point_smoothing_passes 1 \
    --steps_per_interval 4 \
    --ode_solver Euler \
    --STEP_SIZE 1.0 \
    --velocity_scale "$VELOCITY_SCALE" \
    --epoches "$EPOCHES" \
    --lr "$LEARNING_RATE" \
    --lr_scheduler plateau \
    --lr_scheduler_factor 0.5 \
    --lr_scheduler_patience 40 \
    --lr_scheduler_threshold 1e-5 \
    --min_learning_rate 0.00005 \
    --chamfer_chunk_size 1024 \
    --lambda_feature 0.10 \
    --lambda_dense_ncc "$LAMBDA_DENSE_NCC" \
    --lambda_endpoint "$LAMBDA_ENDPOINT" \
    --lambda_cardiac_edge_ncc "$LAMBDA_CARDIAC_EDGE_NCC" \
    --cardiac_edge_labels 1 2 3 \
    --cardiac_edge_class_weights 2 1 1 \
    --ncc_scales 1 2 4 \
    --ncc_window 5 \
    --dense_splat_sigma 1.5 \
    --cardiac_roi_dilation 8 \
    --cardiac_roi_soft_sigma 1.5 \
    --lambda_smooth 0.20 \
    --lambda_rigid 0.05 \
    --lambda_acceleration 0.05 \
    --lambda_v 0.0001 \
    --grad_clip 1.0 \
    --early_stopping_patience 160 \
    --early_stopping_delta 1e-6 \
    --print_every 10 \
    --dense_field_mode gaussian \
    --dense_interpolation_neighbors 8 \
    --no_gaussian_correction \
    --labelled_slices_only \
    --topology_homology_dimensions 0 1 \
    --topology_max_points 256 \
    --topology_min_persistence 0.02 \
    --topology_drift_scale 0.10 \
    --topology_boundary_radius 3 \
    --no_final_gif \
    --no_final_pointcloud_gif \
    2>&1 | tee "$RUN_DIR/${PATIENT_ID}_registration.log"
}

ensure_raw() {
  [[ -f "$RAW_RESULT_DIR/warped_labels_sequence.nii.gz" ]] || run_registration
  [[ -f "$RAW_RESULT_DIR/warped_labels_sequence.nii.gz" ]] || {
    echo "ERROR: raw labels were not produced in $RAW_RESULT_DIR" >&2
    exit 1
  }
  if [[ ! -f "$MASK_PATH" ]]; then
    "$PYTHON_BIN" - "$SEQUENCE_NPZ" "$RAW_RESULT_DIR/selected_frame_indices.txt" "$MASK_PATH" <<'PY'
import sys
import numpy as np

sequence_path, selected_path, output_path = sys.argv[1:]
with np.load(sequence_path, allow_pickle=False) as data:
    labels = np.asarray(data["labels"], dtype=np.int16)
source = int(np.loadtxt(selected_path, dtype=np.int32).reshape(-1)[0])
mask = np.any(labels[source] > 0, axis=(0, 1))
np.save(output_path, mask.astype(bool))
print("Labelled Z slices:", np.flatnonzero(mask).tolist())
PY
  fi
}

run_physgaussian() {
  ensure_raw
  local before_gif="$PHYS_GAUSSIAN_RESULT_DIR/myo_before_reconstruction.gif"
  local after_gif="$PHYS_GAUSSIAN_RESULT_DIR/myo_after_reconstruction.gif"
  if [[ -f "$PHYS_GAUSSIAN_RESULT_DIR/corrected_myo_sequence.nii.gz" && "$FORCE" != "1" ]]; then
    echo "=== PhysGaussian MYO: reusing $PHYS_GAUSSIAN_RESULT_DIR ==="
  else
    echo "=== Physics-constrained Gaussian 4D MYO reconstruction ==="
    "$PYTHON_BIN" ReconstructMyocardiumPhysGaussian.py \
      --sequence_npz "$SEQUENCE_NPZ" \
      --result_dir "$RAW_RESULT_DIR" \
      --output_dir "$PHYS_GAUSSIAN_RESULT_DIR" \
      --epochs "$PHYS_GAUSSIAN_EPOCHS" \
      --max_runtime_minutes "$PHYS_GAUSSIAN_MAX_MINUTES" \
      --num_gaussians "$PHYS_GAUSSIAN_COUNT" \
      --reconstruction_points "$PHYS_GAUSSIAN_RECON_POINTS" \
      --physics_points "$PHYS_GAUSSIAN_PHYSICS_POINTS" \
      --device "$DEVICE" \
      2>&1 | tee "$RUN_DIR/${PATIENT_ID}_physgaussian.log"
  fi

  if [[ "$SKIP_VISUALIZATION" == "1" ]]; then
    return
  fi
  if [[ -f "$before_gif" && -f "$after_gif" && "$FORCE" != "1" ]]; then
    echo "=== PhysGaussian visualization: reusing two MYO GIFs ==="
    return
  fi
  echo "=== Visualize MYO before and after PhysGaussian reconstruction ==="
  "$PYTHON_BIN" VisualizePhysGaussianMyocardium4D.py \
    --sequence_npz "$SEQUENCE_NPZ" \
    --result_dir "$RAW_RESULT_DIR" \
    --reconstruction_dir "$PHYS_GAUSSIAN_RESULT_DIR" \
    --before_output "$before_gif" \
    --after_output "$after_gif" \
    --duration "$VIS_DURATION"
}

scenario_dir() {
  printf '%s/%s' "$ABLATION_ROOT" "$1"
}

run_raw_scenario() {
  ensure_raw
  local output_dir
  output_dir="$(scenario_dir raw)"
  mkdir -p "$output_dir"
  cp -f "$RAW_RESULT_DIR/warped_labels_sequence.nii.gz" "$output_dir/final_labels_sequence.nii.gz"
  cp -f "$RAW_RESULT_DIR/selected_frame_indices.txt" "$output_dir/selected_frame_indices.txt"
}

run_gaussian_scenario() {
  ensure_raw
  local output_dir
  output_dir="$(scenario_dir raw_gaussian)"
  if [[ -f "$output_dir/final_labels_sequence.nii.gz" && "$FORCE" != "1" ]]; then
    echo "=== Raw + Gaussian: reusing $output_dir ==="
    return
  fi
  echo "=== Ablation: Raw + Gaussian splatting ==="
  "$PYTHON_BIN" TopologyConstrainedGaussianSplatting.py \
    --sequence_npz "$SEQUENCE_NPZ" \
    --result_dir "$RAW_RESULT_DIR" \
    --output_dir "$output_dir" \
    --gaussian_sigmas 0.6 0.9 1.2 \
    --gaussian_max_volume_change 0.25 \
    --gaussian_min_invalid_dice 0.70 \
    --gaussian_min_valid_dice 0.90 \
    --gaussian_min_smoothing_improvement 0.02 \
    --labelled_slices_only \
    --no_gif \
    --no_pointcloud_gif
}

apply_sector() {
  local input_label="$1" output_dir="$2" output_name="$3"
  mkdir -p "$output_dir"
  "$PYTHON_BIN" SectorCorrectNODEOLabels.py \
    --input "$input_label" \
    --output_dir "$output_dir" \
    --output_name "$output_name" \
    --postprocess_mode sector \
    --labelled_slice_mask "$MASK_PATH" \
    --rv_deformation_dir "$RAW_RESULT_DIR" \
    --n_sectors 72 \
    --window_size 7 \
    --contour_window 9 \
    --pixel_spacing 1.8 1.8 \
    --rv_sdf_sigma 0.5 \
    --rv_temporal_weight 0.85 \
    --rv_temporal_max_area_change 0.15 \
    --rv_temporal_max_scale_step 0.15 \
    --rv_myo_max_gap 0 \
    --rv_myo_min_contact_pixels "$RV_MYO_MIN_CONTACT_PIXELS"
}

apply_gaussian_contours() {
  local input_label="$1" output_dir="$2" output_name="$3"
  mkdir -p "$output_dir"
  "$PYTHON_BIN" SectorCorrectNODEOLabels.py \
    --input "$input_label" \
    --output_dir "$output_dir" \
    --output_name "$output_name" \
    --postprocess_mode gaussian_contours \
    --anatomy_gaussian_sigma "$ANATOMY_GAUSSIAN_SIGMA" \
    --labelled_slice_mask "$MASK_PATH" \
    --rv_myo_max_gap 0 \
    --rv_myo_min_contact_pixels "$RV_MYO_MIN_CONTACT_PIXELS"
}

run_sector_scenario() {
  ensure_raw
  local output_dir
  output_dir="$(scenario_dir raw_sector)"
  if [[ -f "$output_dir/final_labels_sequence.nii.gz" && "$FORCE" != "1" ]]; then
    echo "=== Raw + Sector: reusing $output_dir ==="
    return
  fi
  echo "=== Ablation: Raw + Sector ==="
  apply_sector \
    "$RAW_RESULT_DIR/warped_labels_sequence.nii.gz" \
    "$output_dir" \
    final_labels_sequence.nii.gz
}

run_full_scenario() {
  run_gaussian_scenario
  local gaussian_dir output_dir sector_dir sector_label
  gaussian_dir="$(scenario_dir raw_gaussian)"
  output_dir="$(scenario_dir raw_gaussian_sector_contour)"
  sector_dir="$output_dir/01_sector"
  sector_label="$sector_dir/labels_after_sector.nii.gz"
  if [[ -f "$output_dir/final_labels_sequence.nii.gz" && "$FORCE" != "1" ]]; then
    echo "=== Full post-processing: reusing $output_dir ==="
    return
  fi
  mkdir -p "$sector_dir" "$output_dir"
  echo "=== Full: Gaussian -> Sector ==="
  apply_sector \
    "$gaussian_dir/final_labels_sequence.nii.gz" \
    "$sector_dir" \
    "$(basename "$sector_label")"
  echo "=== Full: Gaussian contour smoothing ==="
  apply_gaussian_contours \
    "$sector_label" \
    "$output_dir" \
    final_labels_sequence.nii.gz
}

visualize_scenario() {
  local name="$1" output_dir label_path
  output_dir="$(scenario_dir "$name")"
  label_path="$output_dir/final_labels_sequence.nii.gz"
  [[ -f "$label_path" ]] || return 0
  echo "=== Visualize $name ==="
  "$PYTHON_BIN" VisualizePointCloud4D.py \
    --result_dir "$RAW_RESULT_DIR" \
    --predicted_source warped \
    --label_path "$label_path" \
    --label_name "$name" \
    --slice_axis z \
    --all_labelled_slices \
    --slice_mask_path "$MASK_PATH" \
    --output_dir "$output_dir/all_labelled_slices" \
    --duration "$VIS_DURATION" \
    --overlay_alpha 0.45
}

evaluate_available() {
  local args=() name path
  for name in raw raw_gaussian raw_sector raw_gaussian_sector_contour; do
    path="$(scenario_dir "$name")/final_labels_sequence.nii.gz"
    [[ -f "$path" ]] && args+=(--scenario "$name=$path")
  done
  ((${#args[@]})) || return 0
  "$PYTHON_BIN" EvaluatePointODEAblation.py \
    --sequence_npz "$SEQUENCE_NPZ" \
    --raw_result_dir "$RAW_RESULT_DIR" \
    --slice_mask "$MASK_PATH" \
    --min_rv_myo_contact_pixels "$RV_MYO_MIN_CONTACT_PIXELS" \
    --output_dir "$ABLATION_ROOT" \
    "${args[@]}"
}

run_selected_scenario() {
  case "$1" in
    raw) run_raw_scenario ;;
    raw_gaussian) run_gaussian_scenario ;;
    raw_sector) run_sector_scenario ;;
    raw_gaussian_sector_contour) run_full_scenario ;;
  esac
}

case "$MODE" in
  preprocess) run_preprocess ;;
  register) run_registration ;;
  gaussian) run_gaussian_scenario ;;
  physgaussian) run_physgaussian ;;
  sector) run_sector_scenario ;;
  contour) run_full_scenario ;;
  visualize)
    ensure_raw
    for name in raw raw_gaussian raw_sector raw_gaussian_sector_contour; do
      visualize_scenario "$name"
    done
    ;;
  full)
    run_preprocess
    run_registration
    run_full_scenario
    if [[ "$SKIP_VISUALIZATION" != "1" ]]; then
      visualize_scenario raw_gaussian_sector_contour
    fi
    evaluate_available
    ;;
  ablation)
    run_preprocess
    run_registration
    if [[ "$SCENARIO" == "all" ]]; then
      for name in raw raw_gaussian raw_sector raw_gaussian_sector_contour; do
        run_selected_scenario "$name"
      done
    else
      run_selected_scenario "$SCENARIO"
    fi
    if [[ "$SKIP_VISUALIZATION" != "1" ]]; then
      if [[ "$SCENARIO" == "all" ]]; then
        for name in raw raw_gaussian raw_sector raw_gaussian_sector_contour; do
          visualize_scenario "$name"
        done
      else
        visualize_scenario "$SCENARIO"
      fi
    fi
    evaluate_available
    ;;
esac

echo "=== Completed: $MODE ==="
echo "Patient:          $PATIENT_ID"
echo "Sequence NPZ:     $SEQUENCE_NPZ"
echo "Raw result:       $RAW_RESULT_DIR"
echo "Ablation root:    $ABLATION_ROOT"
echo "PhysGaussian MYO:  $PHYS_GAUSSIAN_RESULT_DIR"
echo "Final labels:     $(scenario_dir raw_gaussian_sector_contour)/final_labels_sequence.nii.gz"
echo "Ablation summary: $ABLATION_ROOT/ablation_summary.csv"
