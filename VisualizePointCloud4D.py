"""Animate final PointODE/Gaussian predictions against their target frames."""

import argparse
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np

from VisualizeRegistrationGIF import LABEL_COLORS, overlay_label


def _numbered_paths(result_dir, pattern):
    paths = glob.glob(os.path.join(result_dir, pattern))

    def number(path):
        match = re.search(r"_t(\d+)\.nii(?:\.gz)?$", os.path.basename(path))
        return int(match.group(1)) if match else -1

    return sorted(paths, key=number)


def _load_nifti(path):
    return np.asarray(nib.load(path).get_fdata())


def load_final_visualization_data(
        result_dir, predicted_source="auto", label_source="auto",
        label_path_override=None, label_name_override=None):
    corrected_paths = _numbered_paths(result_dir, "corrected_t*.nii.gz")
    warped_paths = _numbered_paths(result_dir, "warped_t*.nii.gz")
    if predicted_source == "corrected" or (predicted_source == "auto" and corrected_paths):
        predicted_paths = corrected_paths
        predicted_name = "corrected"
    else:
        predicted_paths = warped_paths
        predicted_name = "warped"
    if not predicted_paths:
        raise FileNotFoundError("No corrected_t*.nii.gz or warped_t*.nii.gz found in %s." % result_dir)

    target_paths = _numbered_paths(result_dir, "fixed_t*.nii.gz")
    if len(target_paths) != len(predicted_paths):
        raise ValueError(
            "Found %d predicted frames but %d target frames in %s."
            % (len(predicted_paths), len(target_paths), result_dir)
        )
    predicted = np.stack([_load_nifti(path) for path in predicted_paths], axis=0).astype(np.float32)
    target = np.stack([_load_nifti(path) for path in target_paths], axis=0).astype(np.float32)

    gaussian_path = os.path.join(result_dir, "gaussian_labels_sequence.nii.gz")
    propagated_path = os.path.join(result_dir, "warped_labels_sequence.nii.gz")
    if label_path_override is not None:
        label_path = os.path.abspath(label_path_override)
        label_name = label_name_override or os.path.basename(label_path)
    elif label_source == "gaussian" or (label_source == "auto" and os.path.exists(gaussian_path)):
        label_path = gaussian_path
        label_name = "gaussian"
    else:
        label_path = propagated_path
        label_name = "propagated"
    if not os.path.exists(label_path):
        raise FileNotFoundError(
            "No final propagated label sequence found. Expected %s or %s."
            % (gaussian_path, propagated_path)
        )
    predicted_labels = _load_nifti(label_path).astype(np.int16)
    expected_label_shape = (predicted.shape[0],) + predicted.shape[1:]
    if predicted_labels.shape != expected_label_shape:
        raise ValueError(
            "Expected label sequence shape %s, got %s from %s."
            % (expected_label_shape, predicted_labels.shape, label_path)
        )

    fixed_label_paths = _numbered_paths(result_dir, "fixed_label_t*.nii.gz")
    fixed_labels = {}
    for path in fixed_label_paths:
        match = re.search(r"_t(\d+)\.nii(?:\.gz)?$", os.path.basename(path))
        if match:
            fixed_labels[int(match.group(1)) - 1] = _load_nifti(path).astype(np.int16)

    indices_path = os.path.join(result_dir, "selected_frame_indices.txt")
    if os.path.exists(indices_path):
        selected = np.loadtxt(indices_path, dtype=np.int32).reshape(-1)
        original_indices = selected[1:] if selected.size == predicted.shape[0] + 1 else np.arange(predicted.shape[0])
    else:
        original_indices = np.arange(predicted.shape[0])
    return {
        "predicted": predicted,
        "target": target,
        "predicted_labels": predicted_labels,
        "fixed_labels": fixed_labels,
        "original_indices": original_indices,
        "predicted_name": predicted_name,
        "label_name": label_name,
    }


def resolve_slice_index(label_sequence, spatial_shape, slice_axis="z", slice_index=None):
    if len(spatial_shape) == 2:
        return None, None
    axis_names = {"x": 0, "y": 1, "z": 2}
    axis = axis_names[slice_axis]
    if slice_index is None:
        reduce_axes = tuple(index for index in range(1, label_sequence.ndim) if index != axis + 1)
        area = np.sum(label_sequence > 0, axis=(0,) + reduce_axes)
        slice_index = int(np.argmax(area)) if np.any(area > 0) else spatial_shape[axis] // 2
    if slice_index < 0 or slice_index >= spatial_shape[axis]:
        raise ValueError(
            "slice_index %d is outside [0, %d) for axis %s."
            % (slice_index, spatial_shape[axis], slice_axis)
        )
    return axis, int(slice_index)


def extract_slice(array, axis, slice_index):
    if array.ndim == 2:
        return array
    return np.take(array, slice_index, axis=axis)


def _intensity_limits(target, predicted):
    finite = np.concatenate([
        target[np.isfinite(target)].reshape(-1),
        predicted[np.isfinite(predicted)].reshape(-1),
    ])
    if finite.size == 0:
        return 0.0, 1.0
    low, high = np.percentile(finite, [1, 99])
    if high <= low:
        high = low + 1.0
    return float(low), float(high)


def _gray_rgb(image, low, high):
    scaled = np.clip((image.astype(np.float32) - low) / (high - low), 0.0, 1.0)
    gray = (scaled * 255).astype(np.uint8)
    return np.stack([gray] * 3, axis=-1)


def _label_rgb(label):
    output = np.zeros(label.shape + (3,), dtype=np.uint8)
    for value, color in LABEL_COLORS.items():
        output[label == value] = color
    return output


def render_comparison_frame(
        target,
        predicted,
        predicted_label,
        fixed_label,
        frame_number,
        original_index,
        intensity_limits,
        error_limit,
        overlay_alpha=0.45,
        contour_only=False,
        predicted_name="corrected",
        label_name="gaussian",
        frame_context=None):
    low, high = intensity_limits
    target_rgb = _gray_rgb(target, low, high)
    predicted_rgb = _gray_rgb(predicted, low, high)
    target_overlay = overlay_label(
        target_rgb, fixed_label, alpha=overlay_alpha, contour_only=contour_only
    )
    predicted_overlay = overlay_label(
        predicted_rgb, predicted_label, alpha=overlay_alpha, contour_only=contour_only
    )
    error = np.abs(predicted.astype(np.float32) - target.astype(np.float32))

    figure, axes = plt.subplots(2, 3, figsize=(11, 7), dpi=110)
    axes[0, 0].imshow(target_rgb, origin="lower")
    axes[0, 0].set_title("Target frame")
    axes[0, 1].imshow(predicted_rgb, origin="lower")
    axes[0, 1].set_title("Predicted (%s)" % predicted_name)
    error_image = axes[0, 2].imshow(
        error, cmap="magma", origin="lower", vmin=0.0, vmax=error_limit
    )
    axes[0, 2].set_title("Absolute error")
    figure.colorbar(error_image, ax=axes[0, 2], fraction=0.046, pad=0.03)

    axes[1, 0].imshow(target_overlay, origin="lower")
    axes[1, 0].set_title("Target + ground truth" if fixed_label is not None else "Target + ground truth (N/A)")
    axes[1, 1].imshow(predicted_overlay, origin="lower")
    axes[1, 1].set_title("Predicted + %s label" % label_name)
    label_values = np.asarray([0, 1, 2, 3], dtype=np.int16)
    label_map = np.searchsorted(label_values, predicted_label)
    label_cmap = ListedColormap([
        (0.0, 0.0, 0.0),
        tuple(channel / 255.0 for channel in LABEL_COLORS[1]),
        tuple(channel / 255.0 for channel in LABEL_COLORS[2]),
        tuple(channel / 255.0 for channel in LABEL_COLORS[3]),
    ])
    axes[1, 2].imshow(label_map, cmap=label_cmap, origin="lower", vmin=0, vmax=3)
    axes[1, 2].set_title("Propagated label")

    for axis in axes.reshape(-1):
        axis.set_xticks([])
        axis.set_yticks([])
    legend = [
        Patch(facecolor=np.asarray(LABEL_COLORS[1]) / 255.0, label="RV"),
        Patch(facecolor=np.asarray(LABEL_COLORS[2]) / 255.0, label="MYO"),
        Patch(facecolor=np.asarray(LABEL_COLORS[3]) / 255.0, label="LV"),
    ]
    figure.legend(handles=legend, loc="lower center", ncol=3, frameon=False)
    title = "Time %d | original frame index %d" % (frame_number, int(original_index))
    if frame_context:
        title += " | %s" % frame_context
    figure.suptitle(title, fontsize=12)
    figure.tight_layout(rect=(0, 0.05, 1, 0.95))
    figure.canvas.draw()
    rgba = np.asarray(figure.canvas.buffer_rgba()).copy()
    plt.close(figure)
    return rgba[:, :, :3]


def save_pointcloud_4d_visualization(
        result_dir,
        output,
        predicted_source="auto",
        label_source="auto",
        label_path_override=None,
        label_name_override=None,
        slice_axis="z",
        slice_index=None,
        duration=0.35,
        fps=4.0,
        overlay_alpha=0.45,
        contour_only=False):
    import imageio.v2 as imageio

    data = load_final_visualization_data(
        result_dir,
        predicted_source=predicted_source,
        label_source=label_source,
        label_path_override=label_path_override,
        label_name_override=label_name_override,
    )
    predicted = data["predicted"]
    target = data["target"]
    labels = data["predicted_labels"]
    axis, resolved_slice = resolve_slice_index(
        labels, predicted.shape[1:], slice_axis=slice_axis, slice_index=slice_index
    )
    intensity_limits = _intensity_limits(target, predicted)
    error_values = np.abs(predicted - target)
    finite_error = error_values[np.isfinite(error_values)]
    error_limit = float(np.percentile(finite_error, 99)) if finite_error.size else 1.0
    error_limit = max(error_limit, 1e-6)

    frames = []
    for index in range(predicted.shape[0]):
        fixed_label = data["fixed_labels"].get(index)
        frames.append(render_comparison_frame(
            extract_slice(target[index], axis, resolved_slice),
            extract_slice(predicted[index], axis, resolved_slice),
            extract_slice(labels[index], axis, resolved_slice),
            None if fixed_label is None else extract_slice(fixed_label, axis, resolved_slice),
            frame_number=index + 1,
            original_index=data["original_indices"][index],
            intensity_limits=intensity_limits,
            error_limit=error_limit,
            overlay_alpha=overlay_alpha,
            contour_only=contour_only,
            predicted_name=data["predicted_name"],
            label_name=data["label_name"],
        ))

    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    extension = os.path.splitext(output)[1].lower()
    if extension == ".gif":
        imageio.mimsave(output, frames, duration=duration, loop=0)
    elif extension in (".mp4", ".m4v"):
        with imageio.get_writer(output, fps=fps, codec="libx264", quality=8) as writer:
            for frame in frames:
                writer.append_data(frame)
    else:
        raise ValueError("output must end with .gif, .mp4, or .m4v.")
    return output, len(frames), resolved_slice, data["predicted_name"], data["label_name"]


def main(config):
    if config.all_labelled_slices:
        if config.slice_axis != "z":
            raise ValueError("--all_labelled_slices currently requires --slice_axis z.")
        data = load_final_visualization_data(
            config.result_dir,
            predicted_source=config.predicted_source,
            label_source=config.label_source,
            label_path_override=config.label_path,
            label_name_override=config.label_name,
        )
        if config.slice_mask_path is not None:
            slice_mask = np.asarray(
                np.load(config.slice_mask_path), dtype=bool
            ).reshape(-1)
        else:
            slice_mask = np.any(data["predicted_labels"] > 0, axis=(0, 1, 2))
        if slice_mask.size != data["predicted_labels"].shape[-1]:
            raise ValueError(
                "Slice mask length %d does not match Z size %d."
                % (slice_mask.size, data["predicted_labels"].shape[-1])
            )
        output_dir = config.output_dir
        if output_dir is None:
            output_dir = os.path.join(config.result_dir, "all_labelled_slices")
        os.makedirs(output_dir, exist_ok=True)
        slice_indices = np.flatnonzero(slice_mask).tolist()
        for slice_index in slice_indices:
            output = os.path.join(
                output_dir, "registration_label_z%02d.gif" % slice_index
            )
            save_pointcloud_4d_visualization(
                result_dir=config.result_dir,
                output=output,
                predicted_source=config.predicted_source,
                label_source=config.label_source,
                label_path_override=config.label_path,
                label_name_override=config.label_name,
                slice_axis="z",
                slice_index=slice_index,
                duration=config.duration,
                fps=config.fps,
                overlay_alpha=config.overlay_alpha,
                contour_only=config.label_contours,
            )
            print("Saved slice z=%d: %s" % (slice_index, output))
        print("Saved %d labelled-slice GIFs to: %s" % (len(slice_indices), output_dir))
        return
    if config.output is None:
        raise ValueError("--output is required unless --all_labelled_slices is used.")
    output, frame_count, slice_index, predicted_name, label_name = save_pointcloud_4d_visualization(
        result_dir=config.result_dir,
        output=config.output,
        predicted_source=config.predicted_source,
        label_source=config.label_source,
        label_path_override=config.label_path,
        label_name_override=config.label_name,
        slice_axis=config.slice_axis,
        slice_index=config.slice_index,
        duration=config.duration,
        fps=config.fps,
        overlay_alpha=config.overlay_alpha,
        contour_only=config.label_contours,
    )
    print("Saved:", output)
    print("Frames:", frame_count)
    print("Predicted source:", predicted_name)
    print("Label source:", label_name)
    if slice_index is not None:
        print("Slice:", config.slice_axis, slice_index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--all_labelled_slices",
        "--all_labeled_slices",
        action="store_true",
        dest="all_labelled_slices",
        help="Write one 2x3 comparison GIF for every Z slice containing labels.",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Output directory used with --all_labelled_slices.",
    )
    parser.add_argument(
        "--slice_mask_path",
        default=None,
        help="Optional labelled_slice_mask.npy used to select Z slices.",
    )
    parser.add_argument("--predicted_source", choices=["auto", "corrected", "warped"], default="auto")
    parser.add_argument("--label_source", choices=["auto", "gaussian", "propagated"], default="auto")
    parser.add_argument("--label_path", default=None)
    parser.add_argument("--label_name", default=None)
    parser.add_argument("--slice_axis", choices=["x", "y", "z"], default="z")
    parser.add_argument("--slice_index", type=int, default=None)
    parser.add_argument("--duration", type=float, default=0.35)
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--overlay_alpha", type=float, default=0.45)
    parser.add_argument("--label_contours", action="store_true")
    main(parser.parse_args())
