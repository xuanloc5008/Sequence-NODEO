"""Visualize a cropped preprocessed 3D+t sequence before registration."""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from VisualizePointCloud4D import _gray_rgb, _intensity_limits
from VisualizeRegistrationGIF import LABEL_COLORS, overlay_label


def load_preprocessed_sequence(path):
    with np.load(path, allow_pickle=True) as data:
        if "sequence" not in data:
            raise KeyError("%s does not contain a 'sequence' array." % path)
        sequence = np.asarray(data["sequence"], dtype=np.float32)
        if sequence.ndim not in (3, 4):
            raise ValueError(
                "Expected sequence shape [T, H, W] or [T, X, Y, Z], got %s."
                % (sequence.shape,)
            )
        labels = np.asarray(data["labels"], dtype=np.int16) if "labels" in data else None
        available = (
            np.asarray(data["label_available"], dtype=bool)
            if "label_available" in data
            else np.zeros(sequence.shape[0], dtype=bool)
        )
        if labels is not None and labels.shape != sequence.shape:
            raise ValueError("Label shape %s does not match sequence %s." % (labels.shape, sequence.shape))
        if available.shape != (sequence.shape[0],):
            raise ValueError("label_available must have shape (%d,)." % sequence.shape[0])
        metadata = {
            "patient_id": str(data["patient_id"].item()) if "patient_id" in data else "unknown",
            "source_path": str(data["source_path"].item()) if "source_path" in data else "",
            "voxel_spacing": (
                np.asarray(data["voxel_spacing"], dtype=np.float32)
                if "voxel_spacing" in data
                else np.ones(sequence.ndim - 1, dtype=np.float32)
            ),
            "ed_frame": int(data["ed_frame_index0"].item()) if "ed_frame_index0" in data else None,
            "es_frame": int(data["es_frame_index0"].item()) if "es_frame_index0" in data else None,
        }
    return sequence, labels, available, metadata


def resolve_orthogonal_slices(sequence, labels=None, label_available=None, requested=None):
    spatial_shape = sequence.shape[1:]
    if len(spatial_shape) == 2:
        return (None,)
    requested = [None, None, None] if requested is None else list(requested)
    if len(requested) != 3:
        raise ValueError("requested slices must contain x, y, and z indices.")
    foreground = None
    if labels is not None:
        if label_available is not None and np.any(label_available):
            foreground = labels[np.asarray(label_available, dtype=bool)] > 0
        elif np.any(labels > 0):
            foreground = labels > 0
    resolved = []
    for axis, size in enumerate(spatial_shape):
        index = requested[axis]
        if index is None:
            if foreground is None:
                index = size // 2
            else:
                reduce_axes = tuple(i for i in range(1, foreground.ndim) if i != axis + 1)
                area = np.sum(foreground, axis=(0,) + reduce_axes)
                index = int(np.argmax(area)) if np.any(area) else size // 2
        if index < 0 or index >= size:
            raise ValueError("Slice %d is outside axis %d with size %d." % (index, axis, size))
        resolved.append(int(index))
    return tuple(resolved)


def _extract_slice(volume, axis, index):
    if volume.ndim == 2:
        return volume
    return np.take(volume, index, axis=axis)


def _phase_name(frame_index, metadata):
    phases = []
    if metadata["ed_frame"] == frame_index:
        phases.append("ED")
    if metadata["es_frame"] == frame_index:
        phases.append("ES")
    return "/".join(phases)


def render_preprocessed_frame(
        sequence,
        labels,
        label_available,
        metadata,
        frame_index,
        slice_indices,
        intensity_limits,
        overlay_alpha=0.45,
        contour_only=False):
    spatial_dims = sequence.ndim - 1
    views = [(None, "Cropped frame")] if spatial_dims == 2 else [
        (2, "Axial z=%d" % slice_indices[2]),
        (1, "Coronal y=%d" % slice_indices[1]),
        (0, "Sagittal x=%d" % slice_indices[0]),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(9.5, 7.0), dpi=110)
    image_axes = [axes[0, 0], axes[0, 1], axes[1, 0]]
    low, high = intensity_limits
    has_label = labels is not None and bool(label_available[frame_index])
    for plot_axis, (spatial_axis, title) in zip(image_axes, views):
        image = _extract_slice(sequence[frame_index], spatial_axis, None if spatial_axis is None else slice_indices[spatial_axis])
        rgb = _gray_rgb(image, low, high)
        if has_label:
            label = _extract_slice(labels[frame_index], spatial_axis, None if spatial_axis is None else slice_indices[spatial_axis])
            rgb = overlay_label(rgb, label, alpha=overlay_alpha, contour_only=contour_only)
        remaining_axes = (
            (0, 1)
            if spatial_axis is None
            else tuple(axis for axis in range(3) if axis != spatial_axis)
        )
        spacing = np.asarray(metadata["voxel_spacing"], dtype=np.float32)
        height_mm = image.shape[0] * float(spacing[remaining_axes[0]])
        width_mm = image.shape[1] * float(spacing[remaining_axes[1]])
        plot_axis.imshow(
            rgb,
            origin="lower",
            extent=(0.0, width_mm, 0.0, height_mm),
            aspect="equal",
        )
        plot_axis.set_title(title + (" + GT label" if has_label else ""))
        plot_axis.set_xticks([])
        plot_axis.set_yticks([])
    for unused_axis in image_axes[len(views):]:
        unused_axis.axis("off")

    timeline = axes[1, 1]
    frame_numbers = np.arange(sequence.shape[0])
    mean_signal = np.mean(sequence, axis=tuple(range(1, sequence.ndim)))
    signal_min, signal_max = float(mean_signal.min()), float(mean_signal.max())
    signal_range = max(signal_max - signal_min, 1e-6)
    normalized_signal = (mean_signal - signal_min) / signal_range
    timeline.plot(frame_numbers, normalized_signal, color="#4c78a8", linewidth=2, label="ROI mean intensity")
    timeline.scatter([frame_index], [normalized_signal[frame_index]], color="#e45756", s=60, zorder=3)
    labelled = np.flatnonzero(label_available)
    if labelled.size:
        timeline.scatter(
            labelled,
            normalized_signal[labelled],
            marker="D",
            color="#54a24b",
            s=38,
            label="Ground-truth available",
            zorder=2,
        )
    timeline.axvline(frame_index, color="#e45756", linewidth=1, alpha=0.7)
    timeline.set_xlim(0, max(sequence.shape[0] - 1, 1))
    timeline.set_ylim(-0.08, 1.08)
    timeline.set_xlabel("Time frame")
    timeline.set_ylabel("Normalized ROI mean")
    timeline.grid(alpha=0.2)
    timeline.legend(loc="best", fontsize=8, frameon=False)

    phase = _phase_name(frame_index, metadata)
    phase_text = " | %s" % phase if phase else ""
    figure.suptitle(
        "%s | preprocessed frame %d/%d%s | shape %s"
        % (
            metadata["patient_id"],
            frame_index,
            sequence.shape[0] - 1,
            phase_text,
            "×".join(str(value) for value in sequence.shape[1:]),
        ),
        fontsize=12,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.canvas.draw()
    rgba = np.asarray(figure.canvas.buffer_rgba()).copy()
    plt.close(figure)
    return rgba[:, :, :3]


def save_preprocessed_sequence_visualization(
        sequence_npz,
        output,
        x_slice=None,
        y_slice=None,
        z_slice=None,
        duration=0.25,
        fps=5.0,
        overlay_alpha=0.45,
        contour_only=False):
    import imageio.v2 as imageio

    sequence, labels, available, metadata = load_preprocessed_sequence(sequence_npz)
    slices = resolve_orthogonal_slices(
        sequence,
        labels=labels,
        label_available=available,
        requested=(x_slice, y_slice, z_slice) if sequence.ndim == 4 else None,
    )
    limits = _intensity_limits(sequence, sequence)
    frames = [
        render_preprocessed_frame(
            sequence,
            labels,
            available,
            metadata,
            frame_index,
            slices,
            limits,
            overlay_alpha=overlay_alpha,
            contour_only=contour_only,
        )
        for frame_index in range(sequence.shape[0])
    ]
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
    return {
        "output": output,
        "frame_count": len(frames),
        "spatial_shape": sequence.shape[1:],
        "slice_indices": slices,
        "label_frames": np.flatnonzero(available).tolist(),
        "patient_id": metadata["patient_id"],
    }


def main(config):
    summary = save_preprocessed_sequence_visualization(
        sequence_npz=config.sequence_npz,
        output=config.output,
        x_slice=config.x_slice,
        y_slice=config.y_slice,
        z_slice=config.z_slice,
        duration=config.duration,
        fps=config.fps,
        overlay_alpha=config.overlay_alpha,
        contour_only=config.label_contours,
    )
    print("Saved:", summary["output"])
    print("Patient:", summary["patient_id"])
    print("Frames:", summary["frame_count"])
    print("Spatial shape:", summary["spatial_shape"])
    print("Slices (x, y, z):", summary["slice_indices"])
    print("Ground-truth label frames:", summary["label_frames"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_npz", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--x_slice", type=int, default=None)
    parser.add_argument("--y_slice", type=int, default=None)
    parser.add_argument("--z_slice", type=int, default=None)
    parser.add_argument("--duration", type=float, default=0.25)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--overlay_alpha", type=float, default=0.45)
    parser.add_argument("--label_contours", action="store_true")
    main(parser.parse_args())
