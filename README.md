## NODEO-DIR
[CVPR 2022] NODEO: A Neural Ordinary Differential Equation Based Optimization Framework for Deformable Image Registration
## Usage
Run Registration.py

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

Then optimize one NODEO parameter set per patient sequence:

```bash
python SequentialRegistration.py \
  --sequence_patterns "./preprocessed_sequences/*_sequence.npz" \
  --savepath ./result_sequence \
  --gif_dir ./registration_gifs
```

`PreprocessACDCSequence.py` crops an LV/RV/myocardium ROI from ACDC label masks when available, falls back to foreground ROI otherwise, and normalizes each frame. `SequentialRegistration.py` then integrates a time-conditioned velocity field with Euler steps and accumulates the image similarity loss over all follow-up frames.
When ACDC ground-truth masks are available next to the 4D file, preprocessing also stores cropped labels and label availability in the `.npz` file.

Sequential registration now keeps the 3D pipeline while supporting:

- adjoint/checkpointed sequential optimization by default; pass `--no_adjoint` to keep the full autograd graph for debugging
- `--ode_solver Euler` or `--ode_solver RK`
- `--network conv`, `--network brainnet`, or `--network mlp` for the per-voxel MLP velocity parameterization described in the paper
- label propagation/evaluation outputs when labels exist in the preprocessed `.npz`: `warped_labels_sequence.nii.gz`, `label_metrics.csv`, and `jacobian_metrics.csv`

Example using RK and the per-voxel MLP:

```bash
python SequentialRegistration.py \
  --sequence_patterns "./preprocessed_sequences/*_sequence.npz" \
  --savepath ./result_sequence_mlp_rk \
  --patient_ids patient001 \
  --network mlp \
  --ode_solver RK \
  --per_frame_eval \
  --save_motion_gif
```

The sequential defaults are tuned for larger cardiac motion: `--steps_per_interval 6`, `--velocity_scale 0.5`, `--mlp_hidden_channels 192`, and `--lambda_df 0.1`. For a heavier run, override with `--steps_per_interval 8 --mlp_hidden_channels 256`.

For faster convergence, use the built-in multi-stage curriculum. It trains coarse motion first, then refines on more frames, then polishes on the full sequence:

```bash
python SequentialRegistration.py \
  --sequence_patterns "./preprocessed_sequences/*_sequence.npz" \
  --savepath ./result_sequence_multistage \
  --patient_ids patient101 \
  --network mlp \
  --multi_stage \
  --per_frame_eval \
  --save_motion_gif \
  --save_checkpoints
```

Default stages are:

```text
coarse: epochs=200 lr=0.005  steps=4 solver=Euler targets=10 velocity_scale=0.7 lambda_df=0.05 lambda_J=2.5
refine: epochs=300 lr=0.003  steps=6 solver=RK    targets=20 velocity_scale=0.6 lambda_df=0.1  lambda_J=3.0
polish: epochs=300 lr=0.0015 steps=8 solver=RK    targets=all velocity_scale=0.6 lambda_df=0.2  lambda_J=3.5
```

Override any stage list with matching positional values, for example:

```bash
--stage_epoches 150 250 250 --stage_max_target_frames 8 20 -1
```

For an already-finished run, evaluate each saved target frame and create the motion GIF without retraining:

```bash
python EvaluateSequenceResults.py \
  --sequence_npz "./preprocessed_sequences/patient001_sequence.npz" \
  --result_dir "./result_sequence_mlp_rk/patient001" \
  --save_motion_gif
```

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
