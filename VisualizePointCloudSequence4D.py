"""Animate observed point clouds converted from a preprocessed sequence."""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from PointCloudRegistration import frame_to_point_cloud, normalized_to_voxel
from VisualizePreprocessedSequence4D import (
    _phase_name,
    load_preprocessed_sequence,
    resolve_orthogonal_slices,
)
from VisualizePointCloud4D import _gray_rgb, _intensity_limits
from VisualizeRegistrationGIF import LABEL_COLORS, overlay_label


def convert_preprocessed_sequence_to_clouds(
        sequence_npz,
        registration_dim=3,
        slice_index=None,
        num_points=1024,
        sampling="gradient",
        seed=0,
        retain_label_points=False):
    sequence, labels, available, metadata = load_preprocessed_sequence(sequence_npz)
    if registration_dim not in (2, 3):
        raise ValueError("registration_dim must be 2 or 3.")
    if registration_dim == 3 and sequence.ndim != 4:
        raise ValueError("3D point clouds require sequence shape [T, X, Y, Z].")

    resolved_slice = None
    converted_sequence = sequence
    converted_labels = labels
    spacing = np.asarray(metadata["voxel_spacing"], dtype=np.float32)
    if registration_dim == 2 and sequence.ndim == 4:
        if slice_index is None:
            resolved_slice = resolve_orthogonal_slices(
                sequence, labels=labels, label_available=available
            )[2]
        else:
            resolved_slice = int(slice_index)
        if resolved_slice < 0 or resolved_slice >= sequence.shape[3]:
            raise ValueError(
                "slice_index %d is outside [0, %d)." % (resolved_slice, sequence.shape[3])
            )
        converted_sequence = sequence[:, :, :, resolved_slice]
        converted_labels = None if labels is None else labels[:, :, :, resolved_slice]
        spacing = spacing[:2]
    elif registration_dim == 2:
        converted_sequence = sequence
        converted_labels = labels

    clouds = []
    for frame_index, frame in enumerate(converted_sequence):
        frame_labels = (
            converted_labels[frame_index]
            if converted_labels is not None and available[frame_index]
            else None
        )
        clouds.append(frame_to_point_cloud(
            frame,
            num_points=num_points,
            sampling=sampling,
            seed=seed + frame_index,
            labels=frame_labels,
            retain_label_points=retain_label_points,
        ))
    metadata = dict(metadata)
    metadata.update({
        "registration_dim": registration_dim,
        "slice_index": resolved_slice,
        "spacing": spacing,
        "sampling": sampling,
        "num_points": int(clouds[0]["points"].shape[0]),
    })
    return converted_sequence, converted_labels, available, clouds, metadata


def _feature_limits(clouds, feature_index, lower_percentile, upper_percentile):
    values = np.concatenate([cloud["features"][:, feature_index] for cloud in clouds])
    low, high = np.percentile(values[np.isfinite(values)], [lower_percentile, upper_percentile])
    if high <= low:
        high = low + 1.0
    return float(low), float(high)


def _physical_points(cloud, shape, spacing):
    points = normalized_to_voxel(cloud["points"], shape)
    return points * np.asarray(spacing, dtype=np.float32)


def _draw_label_points(axis, points, labels, is_3d, point_size):
    if labels is None:
        return
    for value, color in LABEL_COLORS.items():
        mask = labels == value
        if not np.any(mask):
            continue
        rgb = np.asarray(color, dtype=np.float32) / 255.0
        if is_3d:
            axis.scatter(
                points[mask, 1], points[mask, 0], points[mask, 2],
                s=point_size * 1.8, c=[rgb], depthshade=False, alpha=0.9,
            )
        else:
            axis.scatter(
                points[mask, 1], points[mask, 0],
                s=point_size * 1.8, c=[rgb], alpha=0.9,
            )


def _configure_3d_axis(axis, shape, spacing, elevation, azimuth):
    extents = np.asarray(shape, dtype=np.float32) * np.asarray(spacing, dtype=np.float32)
    axis.set_xlim(0, extents[1])
    axis.set_ylim(0, extents[0])
    axis.set_zlim(0, extents[2])
    axis.set_box_aspect((extents[1], extents[0], extents[2]))
    axis.view_init(elev=elevation, azim=azimuth)
    axis.set_xlabel("axis 1 (mm)")
    axis.set_ylabel("axis 0 (mm)")
    axis.set_zlabel("axis 2 (mm)")


def render_observed_cloud_frame(
        sequence,
        labels,
        available,
        clouds,
        metadata,
        frame_index,
        intensity_limits,
        gradient_limits,
        image_limits,
        point_size=7.0,
        point_alpha=0.72,
        elevation=24.0,
        azimuth=-58.0,
        overlay_alpha=0.45,
        cloud_title_prefix="Observed cloud",
        sequence_title="observed point cloud",
        image_title=None):
    frame = sequence[frame_index]
    cloud = clouds[frame_index]
    spacing = metadata["spacing"]
    points = _physical_points(cloud, frame.shape, spacing)
    is_3d = frame.ndim == 3
    figure = plt.figure(figsize=(14, 5.2), dpi=110)
    if is_3d:
        axis_intensity = figure.add_subplot(1, 3, 1, projection="3d")
        axis_gradient = figure.add_subplot(1, 3, 2, projection="3d")
    else:
        axis_intensity = figure.add_subplot(1, 3, 1)
        axis_gradient = figure.add_subplot(1, 3, 2)
    axis_image = figure.add_subplot(1, 3, 3)

    scatter_arguments = {
        "s": point_size,
        "alpha": point_alpha,
        "linewidths": 0,
    }
    if is_3d:
        intensity_plot = axis_intensity.scatter(
            points[:, 1], points[:, 0], points[:, 2],
            c=cloud["features"][:, 0], cmap="gray",
            vmin=intensity_limits[0], vmax=intensity_limits[1],
            depthshade=False, **scatter_arguments,
        )
        gradient_plot = axis_gradient.scatter(
            points[:, 1], points[:, 0], points[:, 2],
            c=cloud["features"][:, 1], cmap="magma",
            vmin=gradient_limits[0], vmax=gradient_limits[1],
            depthshade=False, **scatter_arguments,
        )
        _configure_3d_axis(axis_intensity, frame.shape, spacing, elevation, azimuth)
        _configure_3d_axis(axis_gradient, frame.shape, spacing, elevation, azimuth)
        reference_slice = frame[:, :, frame.shape[2] // 2]
        reference_label = (
            labels[frame_index, :, :, frame.shape[2] // 2]
            if labels is not None and available[frame_index]
            else None
        )
    else:
        intensity_plot = axis_intensity.scatter(
            points[:, 1], points[:, 0], c=cloud["features"][:, 0], cmap="gray",
            vmin=intensity_limits[0], vmax=intensity_limits[1], **scatter_arguments,
        )
        gradient_plot = axis_gradient.scatter(
            points[:, 1], points[:, 0], c=cloud["features"][:, 1], cmap="magma",
            vmin=gradient_limits[0], vmax=gradient_limits[1], **scatter_arguments,
        )
        extents = np.asarray(frame.shape, dtype=np.float32) * np.asarray(spacing)
        for axis in (axis_intensity, axis_gradient):
            axis.set_xlim(0, extents[1])
            axis.set_ylim(0, extents[0])
            axis.set_aspect("equal")
            axis.set_xlabel("axis 1 (mm)")
            axis.set_ylabel("axis 0 (mm)")
        reference_slice = frame
        reference_label = labels[frame_index] if labels is not None and available[frame_index] else None

    _draw_label_points(
        axis_intensity, points, cloud["labels"], is_3d=is_3d, point_size=point_size
    )
    _draw_label_points(
        axis_gradient, points, cloud["labels"], is_3d=is_3d, point_size=point_size
    )
    axis_intensity.set_title("%s — intensity" % cloud_title_prefix)
    axis_gradient.set_title("%s — gradient" % cloud_title_prefix)
    figure.colorbar(intensity_plot, ax=axis_intensity, fraction=0.04, pad=0.08)
    figure.colorbar(gradient_plot, ax=axis_gradient, fraction=0.04, pad=0.08)

    rgb = _gray_rgb(reference_slice, image_limits[0], image_limits[1])
    rgb = overlay_label(rgb, reference_label, alpha=overlay_alpha)
    axis_image.imshow(rgb, cmap="gray", origin="lower")
    if image_title is not None:
        axis_image.set_title(image_title + (" + label" if reference_label is not None else ""))
    elif is_3d:
        axis_image.set_title("Cropped center axial slice" + (" + GT" if reference_label is not None else ""))
    else:
        axis_image.set_title("Cropped input frame" + (" + GT" if reference_label is not None else ""))
    axis_image.set_xticks([])
    axis_image.set_yticks([])

    phase = _phase_name(frame_index, metadata)
    phase_text = " | %s" % phase if phase else ""
    label_text = " | GT-colored points" if cloud["labels"] is not None else ""
    figure.suptitle(
        "%s | %s %d/%d%s | N=%d, %s sampling%s"
        % (
            metadata["patient_id"], sequence_title, frame_index, sequence.shape[0] - 1,
            phase_text, cloud["points"].shape[0], metadata["sampling"], label_text,
        ),
        fontsize=12,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.canvas.draw()
    rgba = np.asarray(figure.canvas.buffer_rgba()).copy()
    plt.close(figure)
    return rgba[:, :, :3]


def save_observed_pointcloud_animation(
        sequence_npz,
        output,
        registration_dim=3,
        slice_index=None,
        num_points=1024,
        sampling="gradient",
        seed=0,
        retain_label_points=False,
        duration=0.25,
        fps=5.0,
        point_size=7.0,
        point_alpha=0.72,
        elevation=24.0,
        azimuth=-58.0,
        overlay_alpha=0.45):
    import imageio.v2 as imageio

    sequence, labels, available, clouds, metadata = convert_preprocessed_sequence_to_clouds(
        sequence_npz,
        registration_dim=registration_dim,
        slice_index=slice_index,
        num_points=num_points,
        sampling=sampling,
        seed=seed,
        retain_label_points=retain_label_points,
    )
    intensity_limits = _feature_limits(clouds, 0, 1, 99)
    gradient_limits = _feature_limits(clouds, 1, 0, 99)
    image_limits = _intensity_limits(sequence, sequence)
    frames = [
        render_observed_cloud_frame(
            sequence, labels, available, clouds, metadata, frame_index,
            intensity_limits, gradient_limits, image_limits,
            point_size=point_size, point_alpha=point_alpha,
            elevation=elevation, azimuth=azimuth,
            overlay_alpha=overlay_alpha,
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
        "point_count": int(clouds[0]["points"].shape[0]),
        "registration_dim": int(registration_dim),
        "slice_index": metadata["slice_index"],
        "label_frames": np.flatnonzero(available).tolist(),
    }


def save_propagated_pointcloud_animation(
        result_dir,
        output,
        predicted_source="auto",
        label_source="auto",
        label_path_override=None,
        label_name_override=None,
        num_points=0,
        sampling="dense",
        duration=0.35,
        fps=4.0,
        point_size=0.45,
        point_alpha=0.60,
        elevation=24.0,
        azimuth=-58.0,
        overlay_alpha=0.45,
        seed=0):
    """Render final predicted volumes and propagated labels in point-cloud form."""
    import imageio.v2 as imageio
    from VisualizePointCloud4D import load_final_visualization_data

    data = load_final_visualization_data(
        result_dir,
        predicted_source=predicted_source,
        label_source=label_source,
        label_path_override=label_path_override,
        label_name_override=label_name_override,
    )
    sequence = data["predicted"]
    labels = data["predicted_labels"]
    available = np.ones(sequence.shape[0], dtype=bool)
    trajectory_path = os.path.join(result_dir, "pointcloud_trajectory.npz")
    spacing = np.ones(sequence.ndim - 1, dtype=np.float32)
    if os.path.exists(trajectory_path):
        with np.load(trajectory_path, allow_pickle=False) as trajectory:
            if "voxel_spacing" in trajectory:
                spacing = np.asarray(trajectory["voxel_spacing"], dtype=np.float32)
    spacing = spacing[:sequence.ndim - 1]
    clouds = [
        frame_to_point_cloud(
            frame,
            num_points=num_points,
            sampling=sampling,
            seed=seed + frame_index,
            labels=labels[frame_index],
        )
        for frame_index, frame in enumerate(sequence)
    ]
    metadata = {
        "patient_id": os.path.basename(os.path.abspath(result_dir)),
        "spacing": spacing,
        "sampling": sampling,
        "ed_frame": None,
        "es_frame": None,
    }
    intensity_limits = _feature_limits(clouds, 0, 1, 99)
    gradient_limits = _feature_limits(clouds, 1, 0, 99)
    image_limits = _intensity_limits(sequence, sequence)
    frames = [
        render_observed_cloud_frame(
            sequence, labels, available, clouds, metadata, frame_index,
            intensity_limits, gradient_limits, image_limits,
            point_size=point_size,
            point_alpha=point_alpha,
            elevation=elevation,
            azimuth=azimuth,
            overlay_alpha=overlay_alpha,
            cloud_title_prefix="Predicted cloud + propagated label",
            sequence_title="propagated point cloud",
            image_title="Predicted frame",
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
    return output, len(frames), int(clouds[0]["points"].shape[0])


def main(config):
    summary = save_observed_pointcloud_animation(
        sequence_npz=config.sequence_npz,
        output=config.output,
        registration_dim=config.registration_dim,
        slice_index=config.slice_index,
        num_points=config.num_points,
        sampling=config.point_sampling,
        seed=config.seed,
        retain_label_points=config.retain_label_points,
        duration=config.duration,
        fps=config.fps,
        point_size=config.point_size,
        point_alpha=config.point_alpha,
        elevation=config.elevation,
        azimuth=config.azimuth,
        overlay_alpha=config.overlay_alpha,
    )
    print("Saved:", summary["output"])
    print("Frames:", summary["frame_count"])
    print("Point count per frame:", summary["point_count"])
    print("Registration dimension:", summary["registration_dim"])
    if summary["slice_index"] is not None:
        print("Slice index:", summary["slice_index"])
    print("Ground-truth label frames:", summary["label_frames"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_npz", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--registration_dim", type=int, choices=[2, 3], default=3)
    parser.add_argument("--slice_index", type=int, default=None)
    parser.add_argument("--num_points", type=int, default=1024)
    parser.add_argument("--point_sampling", choices=["gradient", "uniform", "dense"], default="gradient")
    parser.add_argument("--retain_label_points", action="store_true")
    parser.add_argument("--duration", type=float, default=0.25)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--point_size", type=float, default=7.0)
    parser.add_argument("--point_alpha", type=float, default=0.72)
    parser.add_argument("--elevation", type=float, default=24.0)
    parser.add_argument("--azimuth", type=float, default=-58.0)
    parser.add_argument("--overlay_alpha", type=float, default=0.45)
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args())
