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

To create a GIF after registration has already finished:

```bash
python VisualizeRegistrationGIF.py \
  --sequence_npz "./preprocessed_sequences/patient001_sequence.npz" \
  --result_dir "./result_sequence/patient001" \
  --output "./registration_gifs/patient001_registration.gif"
```

The GIF columns are: `TARGET` baseline frame, `PREDICTED` warped baseline frame, and `FIXED` actual follow-up frame.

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
