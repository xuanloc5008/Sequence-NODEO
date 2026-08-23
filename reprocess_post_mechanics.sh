#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NODEO_REPO="${NODEO_REPO:-$SCRIPT_DIR}"

PATIENT_ID="${1}"
RUN_DIR="${2}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
N_CIRC_SECTORS="${N_CIRC_SECTORS:-6}"
N_LONG_LEVELS="${N_LONG_LEVELS:-3}"
SIGMA_MM="${SIGMA_MM:-5.0}"

PREPROCESS_DIR="$RUN_DIR/preprocessed"
RESULT_DIR="$RUN_DIR/results"
SEQUENCE_NPZ="$PREPROCESS_DIR/${PATIENT_ID}_sequence.npz"
ED_TO_ES_ROOT="$RESULT_DIR/ed_to_es"
ES_TO_ED_ROOT="$RESULT_DIR/es_to_ed"
MERGED_ROOT="$RESULT_DIR/bidirectional_merged"
PATIENT_RESULT_DIR="$MERGED_ROOT/$PATIENT_ID"
MECHANICS_DIR="$RUN_DIR/mechanics"

cd "$NODEO_REPO"
export MPLBACKEND=Agg

echo ">>> Reprocessing Merge for $PATIENT_ID"
"$PYTHON_BIN" MergeBidirectionalPointCloudResults.py \
  --sequence_npz "$SEQUENCE_NPZ" \
  --ed_to_es_dir "$ED_TO_ES_ROOT/$PATIENT_ID" \
  --es_to_ed_dir "$ES_TO_ED_ROOT/$PATIENT_ID" \
  --output_dir "$PATIENT_RESULT_DIR" \
  --slice_axis z \
  --gif_duration 0.35

echo ">>> Reprocessing Sector Correction for $PATIENT_ID"
"$PYTHON_BIN" SectorCorrectNODEOLabels.py \
  --input "$PATIENT_RESULT_DIR/final_labels_sequence.nii.gz" \
  --output_dir "$PATIENT_RESULT_DIR" \
  --output_name "final_labels_sequence_sector_corrected.nii.gz" \
  --save_gif

cp "$PATIENT_RESULT_DIR/final_labels_sequence_sector_corrected.nii.gz" \
   "$PATIENT_RESULT_DIR/final_labels_sequence.nii.gz"

echo ">>> Generating Final Sector Corrected 2x3 Panel GIF for $PATIENT_ID"
"$PYTHON_BIN" VisualizeFinal2x3Panel.py \
  --sequence_npz "$SEQUENCE_NPZ" \
  --predicted_nii "$PATIENT_RESULT_DIR/merged_predicted_sequence.nii.gz" \
  --labels_nii "$PATIENT_RESULT_DIR/final_labels_sequence.nii.gz" \
  --manifest_csv "$PATIENT_RESULT_DIR/merge_manifest.csv" \
  --output_gif "$PATIENT_RESULT_DIR/final_sector_corrected_panel.gif"

echo ">>> Reprocessing Mechanics for $PATIENT_ID"
"$PYTHON_BIN" ComputeCardiacMechanics.py \
  --sequence_npz "$SEQUENCE_NPZ" \
  --merge_dir "$PATIENT_RESULT_DIR" \
  --trajectory_dir "$ED_TO_ES_ROOT/$PATIENT_ID" \
  --df_dir "$ED_TO_ES_ROOT/$PATIENT_ID" \
  --output_dir "$MECHANICS_DIR" \
  --n_circ_sectors "$N_CIRC_SECTORS" \
  --n_long_levels "$N_LONG_LEVELS" \
  --sigma_mm "$SIGMA_MM"

echo "DONE $PATIENT_ID"
