python VisualizeSequenceNPZ.py \
  --sequence_npz "./preprocessed_sequences/patient101_sequence.npz" \
  --output "./previews/patient101_cropped_frames_z5.png" \
  --slice_index 10 \
  --max_frames 12 \
  --columns 4



cd /Users/xuanloc/Documents/NODE/NODEO-DIR

python PreprocessACDCSequence.py \
  --output_dir ./preprocessed_acdc_all \
  --acdc_patterns \
    "/workspace/Sequence-NODEO/ACDC/database/training/patient*/patient*_4d.nii.gz" \
    "/workspace/Sequence-NODEO/ACDC/database/testing/patient*/patient*_4d.nii.gz" \
  --preview_dir ./preprocessed_acdc_all_previews \
  --roi_source labels \
  --roi_labels 1 2 3 \
  --roi_margin 12 \
  --time_axis -1