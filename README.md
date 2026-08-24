## NODEO-DIR
[CVPR 2022] NODEO: A Neural Ordinary Differential Equation Based Optimization Framework for Deformable Image Registration
## Unified ED-to-ES workflow

`run_pointode_pipeline.sh` is the authoritative entrypoint for preprocessing,
PointODE registration, post-processing, visualization, and ablation. A complete
run from raw ACDC NIfTI is:

```bash
./run_pointode_pipeline.sh \
  --raw /workspace/ACDC/database/testing/patient110/patient110_4d.nii.gz \
  --run-dir /workspace/NODEO_runs/patient110/final_run \
  --mode full
```

Run the four post-processing ablations from one shared registration:

```bash
./run_pointode_pipeline.sh \
  --raw /workspace/ACDC/database/testing/patient110/patient110_4d.nii.gz \
  --run-dir /workspace/NODEO_runs/patient110/ablation \
  --mode ablation
```

The scenarios are `raw`, `raw_gaussian`, `raw_sector`, and
`raw_gaussian_sector_contour`. Run only one with `--mode ablation --scenario
raw_sector`. Individual pipeline stages use `--mode preprocess`, `register`,
`gaussian`, `physgaussian`, `sector`, `contour`, or `visualize`. Use `--raw-result DIR` and
`--sequence-npz FILE` to reuse an existing registration.

The default production preset is CUDA, 12,288 points, 1,200 epochs, multi-scale
dense NCC, direct endpoint loss, class-balanced cardiac edge NCC, plateau LR
scheduling, source-labelled slices only, Gaussian sigmas `0.6 0.9 1.2`, 72 MYO
sectors, signed-distance contour sigma `0.8`, and at least 12 RV-MYO contact
pixels. Environment variables such as `NUM_POINTS`, `EPOCHES`, `DEVICE`,
`ANATOMY_GAUSSIAN_SIGMA`, and `RV_MYO_MIN_CONTACT_PIXELS` override the preset.

Outputs are organized under `results/raw/` and `results/ablation/`. The shared
comparison is `results/ablation/ablation_summary.csv`; each scenario also gets
one 2x3 registration/label GIF per source-labelled Z slice.

`run_ed_to_es_gaussian_test.sh` remains only as a compatibility shim. The
bidirectional/full-cycle research workflow remains available separately through
`run_patient_pointode_end_to_end.sh`.

### PhysGaussian-inspired 4D myocardium reconstruction

This patient-specific stage keeps PointODE frozen and fills the ED myocardium
with persistent anisotropic material Gaussians. Their reference centers and
covariances follow the PointODE motion using the PhysGaussian relation
`A_t = F_t A_0 F_t^T`. The Gaussian parameters for non-ED frames are then
corrected jointly using volumetric mask reconstruction, particle/covariance
advection, and the frame-to-frame Conservation-Flux loss. No RGB cameras, MPM,
global pretraining, an implicit neural field, or topology loss are used.
The implementation was designed against XPandora/PhysGaussian commit
`8339ed6aa2cd5d50e1001a254a3d95aea678a956`; no third-party source is vendored.

Run it through the unified workflow:

```bash
PHYS_GAUSSIAN_MAX_MINUTES=60 ./run_pointode_pipeline.sh \
  --raw /path/to/patient110_4d.nii.gz \
  --run-dir /path/to/run/patient110 \
  --mode physgaussian
```

Or run the reconstruction stage on an existing PointODE result:

```bash
python ReconstructMyocardiumPhysGaussian.py \
  --sequence_npz /path/to/patient110_sequence.npz \
  --result_dir /path/to/results/raw/patient110 \
  --output_dir /path/to/results/physgaussian/patient110 \
  --device cuda:0
```

The stage writes the corrected MYO mask sequence, corrected multi-label
sequence, Gaussian density and 4D material parameters, per-frame volume/flux
diagnostics, training history, checkpoint, and density-level meshes. Unless
`--skip-visualization` is supplied, `--mode physgaussian` also writes two matched GIFs
using the same MRI frames, intensity scale, and automatically selected ED-MYO
slice: `myo_before_reconstruction.gif` for propagated MYO and
`myo_after_reconstruction.gif` for reconstructed MYO.

The RTX 4090 preset uses at most 5,000 optimization epochs, 1,024 material
Gaussians, 4,096 reconstruction samples per frame (including boundary hard
negatives), 2,048 flux quadrature
points, and a 60-minute wall-clock stopping limit. These values can be changed
with `PHYS_GAUSSIAN_EPOCHS`, `PHYS_GAUSSIAN_COUNT`,
`PHYS_GAUSSIAN_RECON_POINTS`, `PHYS_GAUSSIAN_PHYSICS_POINTS`, and
`PHYS_GAUSSIAN_MAX_MINUTES`.

## Detailed usage

For sequence-aware NODEO on ACDC 4D NIfTI files, first preprocess each raw patient sequence into a cropped normalized sequence file:

```bash
python PreprocessACDCSequence.py \
  --acdc_patterns "/Volumes/Transcend/ACDC/database/testing/patient*/patient*_4d.nii.gz" \
                  "/Volumes/Transcend/ACDC/database/training/patient*/patient*_4d.nii.gz" \
  --output_dir ./preprocessed_sequences
```

To test preprocessing on a single 4D NIfTI and visualize the cropped ROI:

```bash
python PreprocessACDCSequence.py \
  --single_file "/path/to/patient001_4d.nii.gz" \
  --output_dir ./preprocessed_sequences_debug \
  --preview_dir ./previews \
  --preview_frames 4 \
  --roi_source labels \
  --roi_labels 1 2 3
```

This writes `*_sequence.npz` and `*_roi_preview.png`. In each preview panel, the left image is the original center ROI slice with a red crop box, and the right image is the cropped ROI. For ACDC, `--roi_labels 1 2 3` corresponds to RV, myocardium, and LV. If no `patient*_frame*_gt.nii.gz` mask is found next to the 4D file, preprocessing falls back to foreground cropping.

To inspect the complete cropped 3D+t sequence before running registration:

```bash
python VisualizePreprocessedSequence4D.py \
  --sequence_npz ./preprocessed_sequences_debug/patient003_sequence.npz \
  --output ./preprocessed_sequences_debug/patient003_preprocessed_4d.gif \
  --duration 0.25
```

The animation shows synchronized axial, coronal, and sagittal planes, plus the
ROI mean-intensity timeline. Slice positions are selected from the largest
labelled cross-sections when labels exist, otherwise the volume center is used.
ACDC ground truth is overlaid only on frames where it is available. Specify
`--x_slice`, `--y_slice`, or `--z_slice` to override the automatic positions,
or use an `.mp4` output path with `--fps`.

To visualize the same preprocessed sequence after converting every observed
frame to a point cloud, without registration:

```bash
python VisualizePointCloudSequence4D.py \
  --sequence_npz ./preprocessed_sequences_debug/patient003_sequence.npz \
  --output ./preprocessed_sequences_debug/patient003_observed_pointcloud_4d.gif \
  --registration_dim 3 \
  --num_points 1024 \
  --point_sampling gradient
```

The animation uses the same `frame_to_point_cloud` conversion as PointODE and a
fixed physical coordinate system/camera over time. It shows intensity-colored
and gradient-colored clouds beside the cropped image reference. Points are
colored by ground-truth anatomy only on labelled ED/ES frames. This is the
motion of independently sampled observed clouds; particle-correspondence
trajectories become available only after PointODE registration.
For a visualization containing every voxel, use
`--point_sampling dense --num_points 0 --point_size 0.15 --point_alpha 0.16`.

Then optimize one NODEO parameter set per patient sequence:

```bash
python SequentialRegistration.py \
  --sequence_patterns "./preprocessed_sequences/*_sequence.npz" \
  --savepath ./result_sequence \
  --gif_dir ./registration_gifs
```

`PreprocessACDCSequence.py` crops an LV/RV/myocardium ROI from ACDC label masks when available, falls back to foreground ROI otherwise, and normalizes each frame. `SequentialRegistration.py` then integrates a time-conditioned velocity field with Euler steps and accumulates the image similarity loss over all follow-up frames.
When ACDC ground-truth masks are available next to the 4D file, preprocessing also stores cropped labels and label availability in the `.npz` file.

### Sequential PointODE registration on cropped frames

To inspect only the cropped-frame to point-cloud conversion, without running
registration or optimization:

```bash
python PreviewPointCloudConversion.py \
  --sequence_npz ./preprocessed_sequences_debug/patient003_sequence.npz \
  --frame_index 0 \
  --registration_dim 2 \
  --num_points 1024 \
  --point_sampling gradient \
  --output_dir ./pointcloud_previews/patient003
```

When `--slice_index` is omitted, the preview selects the slice with the largest
available labelled area, or the middle slice when that frame has no label. It
writes the exact point/features consumed by PointODE as `.npz`, an ASCII `.ply`
for external viewers, a PNG comparing the crop with sampled intensity/gradient/
labels, and a JSON metadata summary. Use `--registration_dim 3` to convert the
complete cropped volume, or `--point_sampling dense --num_points 0` to inspect
every voxel on a small crop.

The same cropped `*_sequence.npz` files can be converted to point clouds and
optimized independently per patient sequence. `PointCloudSequentialRegistration.py`
uses a PointODE-style hierarchical KNN encoder, point-wise normalization,
parameter-shared ODE feature blocks, a full-resolution velocity decoder, and the
existing sequential Neural ODE solvers:

```bash
python PointCloudSequentialRegistration.py \
  --sequence_patterns "./preprocessed_sequences/*_sequence.npz" \
  --patient_ids patient001 \
  --registration_dim 2 \
  --num_points 1024 \
  --point_sampling gradient \
  --savepath ./result_pointcloud_sequence \
  --device cuda:0
```

Every cropped frame is represented by normalized grid coordinates plus
intensity and gradient-magnitude features. The source particles are integrated
through all observation times, while feature-aware Chamfer matching at every
frame constrains one shared trajectory. The optimizer can additionally splat the
PointODE displacement to a differentiable dense grid and minimize local NCC at
multiple in-plane scales. A direct endpoint term gives the requested ED/ES frame
extra weight:

`L = mean(Chamfer_t) + lambda_dense_ncc * mean(NCC_t) + lambda_cardiac_edge_ncc * mean(EdgeNCC_t | ROI_ED) + lambda_endpoint * (Chamfer_T + NCC_T + lambda_cardiac_edge_ncc * EdgeNCC_T) + regularizers`.

Enable it with:

```bash
--lambda_dense_ncc 0.10 --lambda_endpoint 0.20 \
--lambda_cardiac_edge_ncc 0.10 \
--ncc_scales 1 2 4 --ncc_window 5 --dense_splat_sigma 1.5 \
--cardiac_roi_dilation 8 --cardiac_roi_soft_sigma 1.5
```

For class-balanced cardiac optimization, split the source-label ROI into
independent RV/MYO/LV channels and reserve an equal source-point quota on each
class boundary:

```bash
--cardiac_edge_labels 1 2 3 \
--cardiac_edge_class_weights 2 1 1 \
--class_boundary_sampling \
--class_boundary_labels 1 2 3 \
--class_boundary_fraction 0.75 \
--class_boundary_weights 1 1 1
```

The weights are normalized internally. `2 1 1` gives the weaker RV class half
of the classwise edge objective while still evaluating MYO and LV independently.
Boundary quotas are applied only to the known source ED/ES mask; target-frame
ground truth is never sampled or used by the loss. Training logs report
`cardiac_edge_ncc_by_class` so a class can no longer be hidden by the mean.

Long registration runs can use a real loss-driven learning-rate scheduler:

```bash
--lr_scheduler plateau --lr_scheduler_factor 0.5 \
--lr_scheduler_patience 40 --lr_scheduler_threshold 1e-5 \
--min_learning_rate 0.00005 --early_stopping_patience 160
```

`ReduceLROnPlateau` observes the complete registration objective. The log prints
the active learning rate on every status line and emits a separate message on
each reduction.

The standalone CLI defaults the new weights to zero for backward compatibility;
both provided bash workflows enable them with the values above. Global intensity
NCC remains label-free. Cardiac edge NCC uses only the known source ED/ES label
to define a dilated soft ROI; the target label is never used by optimization.
The final image and label warp defaults to `--dense_field_mode gaussian`, exactly
matching the differentiable displacement splat used during training. Use
`--dense_field_mode knn` only for an explicit legacy ablation. This remains
test-time, sequence-specific optimization; it does not train a registration model
across patients.

`run_patient_pointode_end_to_end.sh` now uses the anchored bidirectional mode by
default (`REGISTRATION_MODE=bidirectional`). Set `REGISTRATION_MODE=full_cycle`
only to reproduce the older single-trajectory full-cycle ablation.

At the end of each patient run, the command now automatically writes
`final_label_propagation.gif` inside that patient's result directory. The GIF
compares target, final prediction, absolute error, available ground truth, and
the propagated label. It prefers Gaussian-corrected images/labels and falls
back to the PointODE warp. Use `--no_final_gif` to disable it, or configure it
with `--final_gif_slice_axis`, `--final_gif_slice_index`,
`--final_gif_duration`, and `--final_gif_label_contours`.

It also writes `final_pointcloud_label_propagation.gif` with the same fixed-camera
point-cloud layout as the preprocessing preview. By default every voxel of each
final predicted frame becomes a point, and RV/MYO/LV propagated labels are
colored at every time point. Use `--no_final_pointcloud_gif` to keep only the
comparison GIF, or reduce its density with `--final_pointcloud_gif_sampling gradient`
and `--final_pointcloud_gif_num_points 4096`.

When the selected source frame has an ACDC label, the label is propagated through
the point trajectory. Forward particles are interpolated into a dense backward
field so the command writes outputs compatible with the image pipeline:

- `df_t*.nii.gz`, `warped_t*.nii.gz`, and `fixed_t*.nii.gz`
- `warped_labels_sequence.nii.gz` and `label_metrics.csv` when labels exist
- `pointcloud_trajectory.npz` containing the sampled clouds and continuous states

#### Merge independent ED->ES and ES->ED PointODE runs

For a complete cardiac cycle, optimize the two physiologic arcs independently
and merge them with the observed ED/ES frames as hard anchors. The predicted
endpoint from each run is retained for QC but never replaces an available ED or
ES ground-truth label:

```bash
python MergeBidirectionalPointCloudResults.py \
  --sequence_npz /workspace/NODEO_runs/patient106/preprocessed/patient106_sequence.npz \
  --ed_to_es_dir /workspace/NODEO_runs/patient106/results/ed_to_es_ablation/patient106 \
  --es_to_ed_dir /workspace/NODEO_runs/patient106/results/es_to_ed_ablation/patient106 \
  --output_dir /workspace/NODEO_runs/patient106/results/bidirectional_merged/patient106 \
  --slice_axis z \
  --gif_duration 0.35
```

The command verifies that the first run follows the forward ED-to-ES interval
and the second follows the wrapped ES-to-ED interval. It writes:

- `merged_target_sequence.nii.gz`, `merged_predicted_sequence.nii.gz`, and
  `merged_labels_sequence.nii.gz` for the full sequence
- `merge_manifest.csv`, recording whether every frame is an ED/ES anchor or
  came from one of the two PointODE runs
- `endpoint_metrics.csv`, evaluating the excluded ED/ES endpoint predictions
- `temporal_transition_qc.csv`, including cyclic volume and centroid jumps at
  the ED/ES seams
- `topology_qc.csv`, with per-frame slice topology and 3D component counts
- `merged_pointcloud_topology_features.csv` and
  `merged_pointcloud_topology_uncertainty.csv`, re-indexing the GUDHI diagnostics
  from both directional runs when those files are present
- `bidirectional_label_propagation.gif`, using the same target/prediction/error/
  propagated-label panel as the single-direction visualizer
- `gaussian_topology_corrected_labels_sequence.nii.gz` and its final-output alias
  `final_labels_sequence.nii.gz`
- `gaussian_label_probabilities.npz`, `gaussian_splat_topology_metrics.csv`,
  `gaussian_temporal_transition_qc.csv`, and `gaussian_topology_qc.csv`
- `bidirectional_gaussian_label_propagation.gif`, comparing the final corrected
  labels against the target sequence

For the current point-cloud model, use `--no_gaussian_correction` in both
directional runs so the merge consumes the raw dense PointODE warp. The merge
then applies a separate conservative dense Gaussian splatting stage: every
labelled voxel contributes to a Gaussian class-density field, RV/LV/MYO
candidates are reconstructed with cardiac topology constraints, and a candidate
is accepted only if it improves topology without exceeding overlap and
per-class volume-change limits. ED and ES anchors are copied exactly and can
never be changed. Raw merged labels are also retained for comparison.

Default Gaussian sigma candidates are `0.6 0.9 1.2` voxels. Tune the safety
limits with `--gaussian_max_volume_change`, `--gaussian_min_invalid_dice`, and
`--gaussian_min_valid_dice`, or disable this post-merge stage with
`--no_gaussian_splatting`.

#### One-direction ED-to-ES + Gaussian ablation

Run the one-direction raw propagation test with the provided wrapper. It now
defaults to 8,192 points and does not apply Gaussian topology postprocessing:

```bash
./run_ed_to_es_gaussian_test.sh \
  /workspace/NODEO_runs/patient106/preprocessed/patient106_sequence.npz \
  /workspace/NODEO_runs/patient106/results/ed_to_es_gaussian_test
```

Inspect `pointode_raw/<patient>/label_metrics.csv` first. Once raw Dice is
acceptable, opt into Gaussian topology correction with `RUN_GAUSSIAN=1`.
The wrapper still refuses Gaussian when mean raw endpoint Dice is below `0.60`;
override that explicit gate with `MIN_RAW_DICE_FOR_GAUSSIAN` only for an ablation:

```bash
RUN_GAUSSIAN=1 ./run_ed_to_es_gaussian_test.sh \
  /workspace/NODEO_runs/patient106/preprocessed/patient106_sequence.npz \
  /workspace/NODEO_runs/patient106/results/ed_to_es_gaussian_retest
```

Both bash workflows enable class-balanced sampling/loss and the plateau
scheduler by default. They accept direct environment overrides, for example:

```bash
NUM_POINTS=12288 EPOCHES=1200 \
CARDIAC_EDGE_CLASS_WEIGHTS="2 1 1" \
CLASS_BOUNDARY_SAMPLING=1 CLASS_BOUNDARY_FRACTION=0.75 \
LR_SCHEDULER=plateau LR_SCHEDULER_PATIENCE=40 \
LR_SCHEDULER_FACTOR=0.5 MIN_LEARNING_RATE=0.00005 \
./run_ed_to_es_gaussian_test.sh /path/patient_sequence.npz /path/output
```

When `RUN_GAUSSIAN=1`, the one-direction wrapper now runs the existing sector
correction after Gaussian splatting by default (`RUN_SECTOR_CORRECTION=1`). It
smooths the inner and outer MYO contours, fills the LV cavity, and uses the
PointODE `df_t*.nii.gz` sequence for conservative temporal RV repair. Gaussian
outputs are retained unchanged; post-sector outputs are written under
`gaussian/<patient>/sector_myo_correction/`. Relevant overrides are
`SECTOR_N_SECTORS`, `SECTOR_WINDOW_SIZE`, `SECTOR_CONTOUR_WINDOW`, and
`SECTOR_PIXEL_SPACING`. Set `RUN_SECTOR_CORRECTION=0` for a Gaussian-only
ablation.

Only the ED source is preserved as an anchor in this ablation. When Gaussian is
enabled, the propagated
ES prediction is corrected rather than replaced with ES ground truth, so
`gaussian_label_metrics.csv` remains a valid endpoint evaluation. The wrapper
automatically writes two complementary views:

- `ed_to_es_gaussian_label_propagation.gif` uses the middle axial slice of the
  cropped volume (`z = Z // 2`).
- `ed_to_es_gaussian_pointcloud_4d.gif` renders the complete 3D crop through
  time. Its default `dense` sampling uses every voxel; reduce it with
  `--pointcloud_sampling gradient --pointcloud_num_points 4096` when needed.

Use `--point_sampling dense --num_points 0` only for small crops. KNN construction
and Chamfer matching scale poorly with very large dense 3D clouds; the default
gradient-weighted sampling reconstructs a dense field with KNN interpolation.
Labels do not affect point sampling by default, so registration remains
unsupervised. `--retain_source_label_points` is available for experiments where
coverage of a small labelled anatomy is more important than that constraint.

The standalone directional registration command also contains the earlier
sparse-point Gaussian correction, enabled by default unless
`--no_gaussian_correction` is passed:

```text
PointODE propagated label
  -> per-slice Betti/topology checks
  -> local topology-uncertainty mask
  -> Gaussian image renderer
  -> uncertainty/confidence fusion
  -> Gaussian label-probability splatting
  -> final topology guard
```

This is image/voxel-domain Gaussian splatting rather than a multi-view camera
renderer. Each sampled source point carries intensity and label probabilities;
its center follows the PointODE trajectory, while its Gaussian scale is estimated
from canonical KNN spacing. Reliable regions retain the dense NODEO warp, and
only topology-uncertain regions are fused with the Gaussian rendering. The final
guard rejects any slice whose combined RV/MYO/LV topology error score becomes
worse than the initially propagated label.

Additional outputs are:

- `gaussian_rendered_t*.nii.gz` and uncertainty-fused `corrected_t*.nii.gz`
- `topology_uncertainty_sequence.nii.gz`
- `gaussian_label_probabilities.npz` and `gaussian_labels_sequence.nii.gz`
- `gaussian_topology_metrics.csv` with before/after Betti diagnostics
- `gaussian_label_metrics.csv` when a target ground-truth label is available

Tune support using `--gaussian_sigma_scale`, `--gaussian_neighbors`,
`--topology_uncertainty_dilation`, and `--topology_uncertainty_boundary`. Use
`--no_gaussian_correction` for the PointODE-only ablation and
`--no_gaussian_topology_guard` to disable the final safety check.

#### Persistent point-cloud topology with GUDHI

The point trajectory is additionally tracked with GUDHI persistent homology.
GUDHI was selected over giotto-tda because this workflow needs direct control of
Rips persistence, persistence diagrams, bottleneck distances, fixed particle
subsampling, and sparse/edge-collapse computation rather than a scikit-learn
feature pipeline. It also supports the repository's Python 3.12 environment.

The tracker applies deterministic farthest-point sampling once on the source
cloud and follows those same particle identities through every PointODE state.
For each requested homology dimension (H0 and H1 by default), it records feature
count, essential count, total/max persistence, persistence entropy, and
bottleneck distances to the previous state, source state, and observed target
cloud. The combined persistence drift is converted to a scalar uncertainty and
projected only onto the propagated-label boundary band before Gaussian fusion.

Outputs are:

- `pointcloud_topology_features.csv`
- `pointcloud_topology_uncertainty.csv`
- `pointcloud_persistence_diagrams.npz`

Relevant options include `--topology_homology_dimensions 0 1`,
`--topology_max_points 256`, `--topology_min_persistence 0.02`,
`--topology_drift_scale 0.10`, and `--topology_boundary_radius 3`. Use
`--no_pointcloud_topology_tracking` for an ablation without persistent homology.
The point cap is important because a full Vietoris-Rips complex can grow very
quickly with cloud size.

#### Visualize final 4D predictions and propagated labels

After point-cloud registration, create a time animation comparing the final
prediction with each target frame:

```bash
python VisualizePointCloud4D.py \
  --result_dir ./result_patient003_full/patient003 \
  --output ./result_patient003_full/patient003/final_4d_comparison.gif \
  --predicted_source auto \
  --label_source auto \
  --slice_axis z \
  --duration 0.35
```

`auto` prefers uncertainty-corrected Gaussian frames and Gaussian probability
labels, falling back to the dense PointODE warp and initially propagated labels.
Each time step shows target, prediction, absolute error, target ground truth when
available, prediction with propagated-label overlay, and the standalone label
mask. For 3D volumes, omit `--slice_index` to select the slice with the largest
propagated-label area, or specify a slice explicitly. Use an `.mp4` output path
and `--fps` for video output.

Sequential registration now keeps the 3D pipeline while supporting:

- adjoint/checkpointed sequential optimization by default; pass `--no_adjoint` to keep the full autograd graph for debugging
- `--ode_solver Euler`, `--ode_solver ERK`/`ESRK`, or `--ode_solver RK4`
- `--ode_solver RK` is kept for old commands, but now maps to the ESRK-15 solver from the extended-stability Runge-Kutta paper
- `--network monai_unet`, `--network nestedmorph`, `--network conv`, `--network brainnet`, or `--network mlp`; `monai_unet` is the default 3D MONAI U-Net velocity field
- MONAI U-Net capacity can be adjusted with `--monai_channels`, `--monai_strides`, and `--monai_num_res_units`
- NestedMorph-style 3D attention velocity fields can be enabled with `--network nestedmorph`; this keeps NODEO's Neural ODE integration and uses a NestedMorph attention backbone only to predict `v_theta(phi,t)`
- label propagation/evaluation outputs when labels exist in the preprocessed `.npz`: `warped_labels_sequence.nii.gz`, `label_metrics.csv`, and `jacobian_metrics.csv`

### NODEO topology-to-sector correction

The focused label-correction workflow is:

```text
NODEO registration
  -> per-frame/per-slice Myo topology detection
  -> divide Myo around its own centroid into n angular sectors
  -> integrate the physical area of every sector
  -> circular sliding-window interpolation over N sectors
  -> reconstruct Myo without RV/LV constraints
  -> smooth the inner and outer Myo contours
  -> fill the complete central cavity with LV
  -> protect corrected Myo/LV
  -> propagate corrected RV from frame t-1 through relative NODEO deformation
  -> fuse propagated RV with spatially supported raw RV at frame t
  -> fall back to Myo/LV anchor-affine propagation if NODEO fields are absent
  -> connect only nearby supported fragments inside a narrow raw-RV corridor
  -> skip geodesic/SDF processing for small RV masks
  -> locally signed-distance smooth larger RV masks with geometric acceptance checks
  -> attach labels in RV -> LV -> Myo priority order
```

Run it on the propagated 3D label frames after NODEO:

```bash
python SectorCorrectNODEOLabels.py \
  --input ./result_sequence/patient105/warped_labels_sequence.nii.gz \
  --output_dir ./result_sequence/patient105/nodeo_sector_corrected \
  --n_sectors 72 \
  --window_size 7 \
  --contour_window 9 \
  --rv_closing_radius 1 \
  --rv_max_connection_distance 3 \
  --rv_corridor_radius 2 \
  --rv_min_fragment_area 2 \
  --rv_small_area_threshold 30 \
  --rv_sdf_sigma 0.5 \
  --rv_temporal_weight 0.85 \
  --rv_temporal_max_area_change 0.15 \
  --rv_temporal_max_scale_step 0.15 \
  --pixel_spacing 1.8 1.8 \
  --save_gif \
  --gif_background_dir ./result_sequence/patient105 \
  --gif_slice 5
```

For sector \(k\), the script evaluates the discrete physical-area integral
\(A_k = \int_{\Omega_k} 1_{\mathrm{myo}}(x,y)\,dA\), using the in-plane pixel
spacing as the quadrature element. The N-sector window then slides circularly
over the complete area profile. Every slice containing Myo is interpolated
whether or not topology marked it as an error; there is no outlier classifier
or threshold. RV and LV do not constrain the sector candidates, center, area
integral, or Myo reconstruction. They are attached only after Myo correction,
then the inner and outer Myo radial profiles are smoothed with
`--contour_window`. The complete region inside the smoothed inner contour is
assigned to LV. RV is corrected afterwards, and Myo is written last so it wins
every RV/LV intersection. Topology is retained as before/after diagnostics in
`sector_topology_slice_metrics.csv`, with the workflow status determined only
from Myo topology. A Myo-only cleanup keeps one connected component and one
central cavity for ventricular ring slices; apical Myo disks remain valid.

RV correction is sequential. After corrected Myo and filled LV are protected,
the corrected RV at frame `t-1` is warped into frame `t`. When `df_t*.nii.gz`
fields are available, the code solves the relative map between NODEO's two
source-to-target transformations and propagates the complete 3D RV, including
motion through slices. The field directory is inferred from the input label
directory when its field count matches, or can be supplied explicitly with
`--rv_deformation_dir`. Without complete fields, propagation falls back to a
per-slice affine estimated from the Myo/LV center and area.

The propagated temporal prior is fused with only the current raw RV supported
near that prior. `--rv_temporal_weight` controls the prior weight, while
`--rv_temporal_max_area_change` bounds sudden area collapse between adjacent
frames. This temporal branch runs before the raw-only topology branch, so even
a current RV with valid `(beta0, beta1) = (1, 0)` is corrected when temporal
evidence exists. Remaining fragment repair is restricted to a narrow corridor
that cannot cross Myo/LV. The slice CSV records temporal reference availability,
method, relative IoU, shift, scale, raw IoU, centroid shift, and area error.

The corrected labels are written to
`warped_labels_sequence_sector_corrected.nii.gz`, and the integrated
before/interpolated/after area of every sector is recorded in
`sector_area_interpolation_metrics.csv`. If `--pixel_spacing` is omitted, the
script reads it from the NIfTI header.

With `--save_gif`, the workflow also writes
`nodeo_sector_correction.gif`. Its first two columns are the original
propagated NODEO label and the corrected label. Supplying
`--gif_background_dir` overlays both label contours on the corresponding
`warped_t*.nii.gz` MRI frames; without it, the GIF contains standalone color
label masks. A third `FIXED` column is added when `fixed_t*.nii.gz` frames are
found in that directory or supplied through `--gif_fixed_dir`. Ground-truth
`fixed_label_t*.nii.gz` contours are overlaid only for frames where those
files exist. New sequential registration runs save fixed MRI frames and
available fixed labels automatically. Use `--gif_output`, `--gif_slice`,
`--gif_duration`, and `--gif_scale` to configure the output.

Example using ESRK-15 and the per-voxel MLP:

```bash
python SequentialRegistration.py \
  --sequence_patterns "./preprocessed_sequences/*_sequence.npz" \
  --savepath ./result_sequence_mlp_erk \
  --patient_ids patient001 \
  --network monai_unet \
  --monai_channels 16 32 64 128 \
  --monai_strides 2 2 2 \
  --ode_solver ERK \
  --per_frame_eval \
  --save_motion_gif
```

The sequential defaults are tuned for larger cardiac motion: `--steps_per_interval 6`, `--velocity_scale 0.5`, `--mlp_hidden_channels 192`, and `--lambda_df 0.1`. For a heavier run, override with `--steps_per_interval 8 --mlp_hidden_channels 256`.

To compare the default MONAI U-Net velocity network with a NestedMorph-style attention velocity network while keeping the same NODEO ODE solver:

```bash
python SequentialRegistration.py \
  --sequence_patterns "./preprocessed_sequences/*_sequence.npz" \
  --savepath ./result_sequence_nestedmorph \
  --patient_ids patient001 \
  --network nestedmorph \
  --nestedmorph_channels 16 32 64 \
  --nestedmorph_heads 1 \
  --nestedmorph_blocks 1 \
  --ode_solver ERK \
  --per_frame_eval
```

For an already-finished run, evaluate each saved target frame and create the motion GIF without retraining:

```bash
python EvaluateSequenceResults.py \
  --sequence_npz "./preprocessed_sequences/patient001_sequence.npz" \
  --result_dir "./result_sequence_mlp_rk/patient001" \
  --save_motion_gif \
  --gif_overlay_labels \
  --gif_show_label_masks \
  --gif_smooth_predicted_labels \
  --gif_predicted_label_smoothing_sigma 0.8 \
  --gif_include_source_frame
```

Use `--gif_label_contours` to draw only label contours over the images. Use `--gif_show_label_masks` to add a second row with standalone color masks. Use `--gif_smooth_predicted_labels` to smooth only the predicted label visualization and reduce jagged edges. Use `--gif_include_source_frame` to prepend an identity frame where `SOURCE`, `PREDICTED`, and `FIXED` are all the source frame. Default label colors are RV red, myocardium green, and LV blue.

For ED/ES-only bidirectional propagation, run registration from ED to ES and from ES to ED, then fuse propagated labels by averaging one-hot label votes:

```bash
python BidirectionalEDESRegistration.py \
  --sequence_patterns "./preprocessed_sequences/*_sequence.npz" \
  --savepath ./result_bidirectional_edes \
  --patient_ids patient101 \
  --network monai_unet \
  --epoches 500 \
  --save_motion_gif \
  --gif_overlay_labels \
  --gif_label_contours \
  --gif_show_label_masks \
  --gif_smooth_predicted_labels \
  --gif_predicted_label_smoothing_sigma 0.8 \
  --gif_include_source_frame
```

This writes direction-specific results under `ED_to_ES/` and `ES_to_ED/`, keeps the original ED/ES labels in the fused sequence, and saves `bidirectional_fused_labels_ED_to_ES.nii.gz` plus a fused-label GIF.

To compare ESRK-15 and Euler on two GPUs at the same time, preprocess the ACDC test set first and then run:

```bash
python RunACDCSolverBenchmark.py \
  --sequence_patterns "./preprocessed_acdc_test/*_sequence.npz" \
  --save_root ./result_acdc_test_solver_benchmark \
  --rk_device cuda:0 \
  --euler_device cuda:1 \
  --network monai_unet \
  --mlp_hidden_channels 256 \
  --steps_per_interval 8 \
  --epoches 800
```

This launches ESRK-15 through the backward-compatible `RK` solver name on GPU 0 and Euler on GPU 1, saves results under `RK/` and `Euler/`, then writes `solver_comparison_summary.csv`. Since ACDC does not provide ground-truth deformation fields, the summary reports deformation quality through image/label alignment and regularity proxies: NCC, MSE, Dice/MCD when labels exist, negative Jacobian ratio, Jacobian volume error, and displacement spatial-gradient energy. Use `--ode_solver RK4` when you need the old classical RK4 baseline.

To create a GIF after registration has already finished:

```bash
python VisualizeRegistrationGIF.py \
  --sequence_npz "./preprocessed_sequences/patient001_sequence.npz" \
  --result_dir "./result_sequence/patient001" \
  --output "./registration_gifs/patient001_registration.gif"
```

The GIF columns are: `SOURCE` frame, `PREDICTED` warped source frame, and `FIXED` actual follow-up frame.

To use the ACDC ED frame as the source frame and deform it to later frames:

```bash
python SequentialRegistration.py \
  --sequence_patterns "./preprocessed_sequences/patient001_sequence.npz" \
  --source_frame ed \
  --savepath ./result_sequence_ed \
  --gif_dir ./registration_gifs_ed \
  --panel_dir ./registration_panels_ed \
  --panel_slice 5 \
  --STEP_SIZE 0.001
```

`SequentialRegistration.py` reads `ed_frame_index0` from the `.npz`; if the `.npz` was created before that metadata existed, it falls back to the raw ACDC `Info.cfg` saved in `source_path`. The selected original frame indices are saved in `selected_frame_indices.txt` under the patient result folder.

To create the ED-source GIF after training:

```bash
python VisualizeRegistrationGIF.py \
  --sequence_npz "./preprocessed_sequences/patient001_sequence.npz" \
  --result_dir "./result_sequence_ed/patient001" \
  --frame_indices_file "./result_sequence_ed/patient001/selected_frame_indices.txt" \
  --output "./registration_gifs_ed/patient001_registration.gif"
```

To create the four-panel PNG view after training:

```bash
python VisualizeRegistrationPanel.py \
  --sequence_npz "./preprocessed_sequences/patient001_sequence.npz" \
  --result_dir "./result_sequence_ed/patient001" \
  --frame_indices_file "./result_sequence_ed/patient001/selected_frame_indices.txt" \
  --output_dir "./registration_panels_ed/patient001" \
  --slice_index 5
```

## ACDC paper-protocol evaluation

The ACDC experiment in the NODEO dynamic-characterization paper evaluates ES-to-ED cardiac motion tracking on three representative LV slices, reports Dice, MCD in millimeters, and the Jacobian volume-preservation error `|| |J| - 1 ||`.

Preprocess ACDC with the in-plane 1.8 mm spacing used by the paper:

```bash
python PreprocessACDCSequence.py \
  --acdc_patterns "/path/to/ACDC/database/training/patient*/patient*_4d.nii.gz" \
                  "/path/to/ACDC/database/testing/patient*/patient*_4d.nii.gz" \
  --output_dir ./preprocessed_acdc_paper \
  --target_xy_spacing 1.8 1.8
```

Run a standalone NODEO pairwise baseline ES-to-ED:

```bash
python PairwiseRegistration.py \
  --sequence_patterns "./preprocessed_acdc_paper/*_sequence.npz" \
  --savepath ./result_acdc_pair_es_to_ed \
  --source_frame es \
  --target_frame ed \
  --network monai_unet \
  --ode_solver RK \
  --per_frame_eval
```

Run NODEO sequence-aware ES-to-ED. `--sequence_to_target --wrap_to_target` rotates the cardiac cycle from ES forward to ED when ED has a lower raw frame index. By default, the similarity term is paper-style `1 - NCC`; `--lambda_mse` defaults to `0`. Add `--lambda_Jvol 0.1` or another tuned value when you want myocardium volume preservation to be optimized during training rather than only reported during evaluation.

```bash
python SequentialRegistration.py \
  --sequence_patterns "./preprocessed_acdc_paper/*_sequence.npz" \
  --savepath ./result_acdc_sequence_es_to_ed \
  --source_frame es \
  --target_frame ed \
  --sequence_to_target \
  --wrap_to_target \
  --network monai_unet \
  --ode_solver RK \
  --per_frame_eval \
  --save_motion_gif \
  --gif_overlay_labels \
  --gif_label_contours
```

To run the same optimizer on one 2D slice while keeping the 3D path available, add:

```bash
--registration_dim 2 --slice_index 5
```

If `--slice_index` is omitted, the code uses the middle LV-labelled slice when labels are available. The default remains `--registration_dim 3` with the 3D MONAI U-Net.

Evaluate both runs with the paper protocol:

```bash
python EvaluateACDCPaperProtocol.py \
  --sequence_patterns "./preprocessed_acdc_paper/*_sequence.npz" \
  --method_root Ours-Pair=./result_acdc_pair_es_to_ed \
                Ours-Sequence=./result_acdc_sequence_es_to_ed \
  --output_dir ./result_acdc_paper_eval
```

This writes:

- `acdc_paper_metrics.csv`: per-patient, per-slice, per-label Dice, MCD-mm, and Jacobian volume error.
- `acdc_paper_summary_by_label.csv`: mean/std grouped by method, slice, and label.
- `acdc_paper_summary.csv`: mean/std grouped by method and slice.
- `paper_table3_sota_reference.csv`: the SOTA reference values from Table 3 for convenient side-by-side comparison.

## Label Index 
OASIS: [2, 3, 4, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24, 28, 41, 42, 43, 46, 47, 49, 50, 51, 52, 53, 54, 60]

CANDI: [2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24, 26, 28, 41, 42, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 60]


## Citation
To cite **NODEO** in your work, please use the following Bibtex entry:

```bibtex
@inproceedings{wu2022nodeo,
  title={NODEO: A Neural Ordinary Differential Equation Based Optimization Framework for Deformable Image Registration},
  author={Wu, Yifan and Jiahao, Tom Z and Wang, Jiancong and Yushkevich, Paul A and Hsieh, M Ani and Gee, James C},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={20804--20813},
  year={2022}
}
