#!/bin/bash
export MPLBACKEND=Agg

DATA_DIR="nodeo-test-set"

echo "============================================================"
echo "  Generating Final Sector Corrected Panel GIFs for All Patients"
echo "============================================================"

for PATIENT_DIR in "$DATA_DIR"/patient*; do
    PATIENT_ID=$(basename "$PATIENT_DIR")
    PATIENT_RESULT_DIR="$PATIENT_DIR/results/bidirectional_merged/$PATIENT_ID"
    SEQUENCE_NPZ="$PATIENT_DIR/preprocessed/${PATIENT_ID}_sequence.npz"

    # Check if the necessary merged files exist (some patients might have failed earlier steps)
    if [ ! -f "$PATIENT_RESULT_DIR/merged_predicted_sequence.nii.gz" ]; then
        echo "  [SKIP] $PATIENT_ID: missing merged_predicted_sequence.nii.gz"
        continue
    fi

    echo "Processing $PATIENT_ID..."
    python VisualizeFinal2x3Panel.py \
      --sequence_npz "$SEQUENCE_NPZ" \
      --predicted_nii "$PATIENT_RESULT_DIR/merged_predicted_sequence.nii.gz" \
      --labels_nii "$PATIENT_RESULT_DIR/final_labels_sequence.nii.gz" \
      --manifest_csv "$PATIENT_RESULT_DIR/merge_manifest.csv" \
      --output_gif "$PATIENT_RESULT_DIR/final_sector_corrected_panel.gif"
done

echo "Done!"
