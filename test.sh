mkdir -p patient102/nodeo_correction_rv_temporal/all_slices

python SectorCorrectNODEOLabels.py \
  --input patient102/warped_labels_sequence.nii.gz \
  --output_dir patient102/nodeo_correction_rv_temporal \
  --rv_deformation_dir patient102 \
  --n_sectors 72 \
  --window_size 7 \
  --contour_window 9 \
  --rv_temporal_weight 0.85 \
  --rv_temporal_max_area_change 0.15 \
  --rv_temporal_max_scale_step 0.15 \
  --pixel_spacing 1.8 1.8 \
  --save_gif \
  --gif_background_dir patient102 \
  --gif_all_slices \
  --gif_output_dir patient102/nodeo_correction_rv_temporal/all_slices \
  --gif_duration 0.2 \
  --gif_scale 4
