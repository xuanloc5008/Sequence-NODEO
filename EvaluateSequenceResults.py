import argparse
import glob
import os

import nibabel as nib
import numpy as np
import torch

from SequentialRegistration import (
    evaluate_sequence_labels,
    save_per_frame_metrics,
)
from Utils import SpatialTransformer
from VisualizeRegistrationGIF import save_registration_gif


def load_frame_indices(result_dir, frame_indices_file=None, frame_indices=None):
    if frame_indices is not None:
        return np.asarray(frame_indices, dtype=np.int32)
    if frame_indices_file is None:
        frame_indices_file = os.path.join(result_dir, "selected_frame_indices.txt")
    if os.path.exists(frame_indices_file):
        return np.loadtxt(frame_indices_file, dtype=np.int32).reshape(-1)
    return None


def load_displacement_fields(result_dir):
    paths = sorted(glob.glob(os.path.join(result_dir, "df_t*.nii.gz")))
    if len(paths) == 0:
        raise FileNotFoundError("No df_t*.nii.gz files found in %s" % result_dir)
    fields = []
    for path in paths:
        data = nib.load(path).get_fdata().astype(np.float32)
        if data.ndim == 5 and data.shape[-2] == 1 and data.shape[-1] == 3:
            data = data[:, :, :, 0, :]
        if data.ndim == 4 and data.shape[-2] == 1 and data.shape[-1] == 2:
            data = data[:, :, 0, :]
        if data.ndim == 4 and data.shape[-1] == 3:
            fields.append(torch.from_numpy(data).permute(3, 0, 1, 2))
        elif data.ndim == 3 and data.shape[-1] == 2:
            fields.append(torch.from_numpy(data).permute(2, 0, 1))
        else:
            raise ValueError("Expected displacement field shape [X, Y, Z, 3] or [X, Y, 2], got %s from %s" % (data.shape, path))
    return torch.stack(fields, dim=0)


def has_displacement_fields(result_dir):
    return len(glob.glob(os.path.join(result_dir, "df_t*.nii.gz"))) > 0


def load_warped_sequence(result_dir):
    paths = sorted(glob.glob(os.path.join(result_dir, "warped_t*.nii.gz")))
    if len(paths) == 0:
        raise FileNotFoundError("No warped_t*.nii.gz files found in %s" % result_dir)
    return torch.stack([
        torch.from_numpy(nib.load(path).get_fdata().astype(np.float32))
        for path in paths
    ], dim=0)


def reconstruct_normalized_phi(device, image_shape, dfs):
    st = SpatialTransformer(image_shape).to(device)
    dummy = torch.zeros(1, 1, *image_shape, dtype=torch.float32, device=device)
    normalized_phi = []
    with torch.no_grad():
        for i in range(dfs.size(0)):
            _, phi = st(dummy, dfs[i:i + 1].to(device), return_phi=True)
            normalized_phi.append(phi.detach().cpu())
    return torch.cat(normalized_phi, dim=0)


def main(config):
    device = torch.device(config.device)
    data = np.load(config.sequence_npz, allow_pickle=False)
    sequence = data["sequence"].astype(np.float32)
    if sequence.ndim != 4:
        raise ValueError("Expected sequence shape [T, X, Y, Z], got %s" % (sequence.shape,))

    selected_indices = load_frame_indices(
        result_dir=config.result_dir,
        frame_indices_file=config.frame_indices_file,
        frame_indices=config.frame_indices,
    )
    if selected_indices is None:
        selected_indices = np.arange(sequence.shape[0])
    selected_sequence = sequence[selected_indices]

    warped = load_warped_sequence(config.result_dir)
    if warped.size(0) != selected_sequence.shape[0] - 1:
        raise ValueError("Expected %d warped files, found %d" % (selected_sequence.shape[0] - 1, warped.size(0)))

    if has_displacement_fields(config.result_dir):
        dfs = load_displacement_fields(config.result_dir)
        if dfs.size(0) != selected_sequence.shape[0] - 1:
            raise ValueError("Expected %d df files, found %d" % (selected_sequence.shape[0] - 1, dfs.size(0)))

        result = {
            "dfs": dfs,
            "dfs_with_grid": reconstruct_normalized_phi(device, tuple(selected_sequence.shape[1:]), dfs),
            "warped": warped,
        }
        metrics_path = save_per_frame_metrics(config, device, selected_sequence, result, selected_indices, config.result_dir)
        print("Saved per-frame metrics:", metrics_path)

        if "labels" in data and "label_available" in data:
            evaluate_sequence_labels(
                config,
                device,
                result,
                data["labels"].astype(np.int16),
                data["label_available"].astype(bool),
                selected_indices,
                config.result_dir,
                voxel_spacing=data["voxel_spacing"].astype(np.float32) if "voxel_spacing" in data else None,
            )
    else:
        print("No df_t*.nii.gz found in %s; skipping deformation metrics and label re-propagation." % config.result_dir)
        print("GIF generation can still use warped_t*.nii.gz and warped_labels_sequence.nii.gz.")

    if config.save_motion_gif:
        output = config.motion_gif_output
        if output is None:
            patient_id = str(data["patient_id"]) if "patient_id" in data else os.path.basename(config.result_dir.rstrip(os.sep))
            output = os.path.join(config.result_dir, "%s_motion.gif" % patient_id)
        output, num_frames, slice_index = save_registration_gif(
            sequence_npz=config.sequence_npz,
            result_dir=config.result_dir,
            output=output,
            slice_index=config.motion_gif_slice,
            duration=config.gif_duration,
            frame_indices=selected_indices,
            overlay_labels=config.gif_overlay_labels,
            overlay_alpha=config.gif_overlay_alpha,
            contour_only=config.gif_label_contours,
            show_label_masks=config.gif_show_label_masks,
            smooth_predicted_labels=config.gif_smooth_predicted_labels,
            predicted_label_smoothing_sigma=config.gif_predicted_label_smoothing_sigma,
            include_source_frame=config.gif_include_source_frame,
        )
        print("Saved motion GIF:", output)
        print("frames:", num_frames)
        print("z slice:", slice_index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_npz", type=str, required=True)
    parser.add_argument("--result_dir", type=str, required=True)
    parser.add_argument("--frame_indices_file", type=str, default=None)
    parser.add_argument("--frame_indices", type=int, nargs="+", default=None)
    parser.add_argument("--NCC_win", type=int, default=21)
    parser.add_argument("--eval_labels", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--save_motion_gif", action="store_true")
    parser.add_argument("--motion_gif_output", type=str, default=None)
    parser.add_argument("--motion_gif_slice", type=int, default=None)
    parser.add_argument("--gif_duration", type=float, default=0.35)
    parser.add_argument("--gif_overlay_labels", action="store_true")
    parser.add_argument("--gif_overlay_alpha", type=float, default=0.45)
    parser.add_argument("--gif_label_contours", action="store_true")
    parser.add_argument("--gif_show_label_masks", action="store_true")
    parser.add_argument("--gif_smooth_predicted_labels", action="store_true")
    parser.add_argument("--gif_predicted_label_smoothing_sigma", type=float, default=0.8)
    parser.add_argument("--gif_include_source_frame", action="store_true")
    parser.add_argument("--device", type=str, default="cpu")
    main(parser.parse_args())
