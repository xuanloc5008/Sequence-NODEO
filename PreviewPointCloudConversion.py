"""Preview cropped-frame to point-cloud conversion without registration."""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from PointCloudRegistration import frame_to_point_cloud, normalized_to_voxel


def load_cropped_frame(sequence_npz, frame_index=0, registration_dim=2, slice_index=None):
    data = np.load(sequence_npz, allow_pickle=False)
    if "sequence" not in data:
        raise ValueError("%s does not contain a 'sequence' array." % sequence_npz)
    sequence = data["sequence"].astype(np.float32)
    if sequence.ndim != 4:
        raise ValueError("Expected sequence shape [T, X, Y, Z], got %s." % (sequence.shape,))
    if frame_index < 0 or frame_index >= sequence.shape[0]:
        raise ValueError("frame_index %d is outside [0, %d)." % (frame_index, sequence.shape[0]))

    labels = None
    label_available = False
    if "labels" in data and "label_available" in data:
        availability = data["label_available"].astype(bool)
        if frame_index < availability.size and availability[frame_index]:
            labels = data["labels"][frame_index].astype(np.int16)
            label_available = True

    frame = sequence[frame_index]
    resolved_slice = None
    if registration_dim == 2:
        if slice_index is None:
            if labels is not None and np.any(labels > 0):
                area_by_slice = np.sum(labels > 0, axis=(0, 1))
                slice_index = int(np.argmax(area_by_slice))
            else:
                slice_index = frame.shape[2] // 2
        if slice_index < 0 or slice_index >= frame.shape[2]:
            raise ValueError("slice_index %d is outside [0, %d)." % (slice_index, frame.shape[2]))
        resolved_slice = int(slice_index)
        frame = frame[:, :, resolved_slice]
        if labels is not None:
            labels = labels[:, :, resolved_slice]
    elif registration_dim != 3:
        raise ValueError("registration_dim must be 2 or 3.")

    metadata = {
        "patient_id": str(data["patient_id"]) if "patient_id" in data else "unknown",
        "frame_index": int(frame_index),
        "registration_dim": int(registration_dim),
        "slice_index": resolved_slice,
        "label_available": bool(label_available),
        "voxel_spacing": (
            data["voxel_spacing"].astype(np.float32).tolist()
            if "voxel_spacing" in data else None
        ),
    }
    return frame, labels, metadata


def write_point_cloud_ply(path, points, features, labels=None):
    points = np.asarray(points, dtype=np.float32)
    features = np.asarray(features, dtype=np.float32)
    if points.shape[1] == 2:
        points_xyz = np.column_stack([points, np.zeros(points.shape[0], dtype=np.float32)])
    elif points.shape[1] == 3:
        points_xyz = points
    else:
        raise ValueError("PLY export expects 2D or 3D points.")
    if labels is None:
        labels = np.zeros(points.shape[0], dtype=np.int16)
    labels = np.asarray(labels, dtype=np.int16).reshape(-1)
    with open(path, "w") as stream:
        stream.write("ply\n")
        stream.write("format ascii 1.0\n")
        stream.write("element vertex %d\n" % points.shape[0])
        stream.write("property float x\nproperty float y\nproperty float z\n")
        stream.write("property float intensity\nproperty float gradient\n")
        stream.write("property int label\n")
        stream.write("end_header\n")
        for point, feature, label in zip(points_xyz, features, labels):
            stream.write(
                "%.8f %.8f %.8f %.8f %.8f %d\n"
                % (point[0], point[1], point[2], feature[0], feature[1], int(label))
            )


def save_preview(path, frame, cloud, max_plot_points=10000):
    points = cloud["points"]
    features = cloud["features"]
    labels = cloud["labels"]
    if points.shape[0] > max_plot_points:
        plot_indices = np.linspace(0, points.shape[0] - 1, max_plot_points).round().astype(int)
    else:
        plot_indices = np.arange(points.shape[0])
    voxel_points = normalized_to_voxel(points[plot_indices], frame.shape)

    if frame.ndim == 2:
        figure, axes = plt.subplots(2, 2, figsize=(11, 9))
        axes[0, 0].imshow(frame, cmap="gray", origin="lower")
        axes[0, 0].set_title("Cropped frame")
        intensity_plot = axes[0, 1].scatter(
            voxel_points[:, 1], voxel_points[:, 0],
            c=features[plot_indices, 0], cmap="gray", s=8,
        )
        axes[0, 1].set_title("Point cloud - intensity")
        figure.colorbar(intensity_plot, ax=axes[0, 1], fraction=0.046)
        gradient_plot = axes[1, 0].scatter(
            voxel_points[:, 1], voxel_points[:, 0],
            c=features[plot_indices, 1], cmap="magma", s=8,
        )
        axes[1, 0].set_title("Point cloud - gradient")
        figure.colorbar(gradient_plot, ax=axes[1, 0], fraction=0.046)
        if labels is not None:
            label_plot = axes[1, 1].scatter(
                voxel_points[:, 1], voxel_points[:, 0],
                c=labels[plot_indices], cmap="tab10", vmin=0, vmax=9, s=8,
            )
            axes[1, 1].set_title("Sampled source labels")
            figure.colorbar(label_plot, ax=axes[1, 1], fraction=0.046)
        else:
            axes[1, 1].hist(features[:, 1], bins=40)
            axes[1, 1].set_title("Gradient feature distribution")
        for axis in axes.reshape(-1):
            axis.set_aspect("equal" if axis is not axes[1, 1] or labels is not None else "auto")
    else:
        figure = plt.figure(figsize=(15, 5))
        center_slice = frame[:, :, frame.shape[2] // 2]
        axis_image = figure.add_subplot(1, 3, 1)
        axis_image.imshow(center_slice, cmap="gray", origin="lower")
        axis_image.set_title("Cropped center slice")
        axis_intensity = figure.add_subplot(1, 3, 2, projection="3d")
        axis_intensity.scatter(
            voxel_points[:, 0], voxel_points[:, 1], voxel_points[:, 2],
            c=features[plot_indices, 0], cmap="gray", s=4,
        )
        axis_intensity.set_title("3D cloud - intensity")
        axis_feature = figure.add_subplot(1, 3, 3, projection="3d")
        color = labels[plot_indices] if labels is not None else features[plot_indices, 1]
        axis_feature.scatter(
            voxel_points[:, 0], voxel_points[:, 1], voxel_points[:, 2],
            c=color, cmap="tab10" if labels is not None else "magma", s=4,
        )
        axis_feature.set_title("3D cloud - labels" if labels is not None else "3D cloud - gradient")
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def preview_conversion(config):
    frame, labels, metadata = load_cropped_frame(
        config.sequence_npz,
        frame_index=config.frame_index,
        registration_dim=config.registration_dim,
        slice_index=config.slice_index,
    )
    cloud = frame_to_point_cloud(
        frame,
        num_points=config.num_points,
        sampling=config.point_sampling,
        seed=config.seed,
        labels=labels,
        retain_label_points=config.retain_label_points,
    )
    os.makedirs(config.output_dir, exist_ok=True)
    suffix = "frame%03d" % config.frame_index
    if metadata["slice_index"] is not None:
        suffix += "_slice%03d" % metadata["slice_index"]
    stem = "%s_%s_pointcloud" % (metadata["patient_id"], suffix)
    npz_path = os.path.join(config.output_dir, stem + ".npz")
    ply_path = os.path.join(config.output_dir, stem + ".ply")
    preview_path = os.path.join(config.output_dir, stem + "_preview.png")
    metadata_path = os.path.join(config.output_dir, stem + "_metadata.json")

    sampled_labels = cloud["labels"]
    np.savez_compressed(
        npz_path,
        points=cloud["points"],
        features=cloud["features"],
        flat_indices=cloud["flat_indices"],
        labels=(
            sampled_labels if sampled_labels is not None
            else np.empty(0, dtype=np.int16)
        ),
        frame_shape=np.asarray(frame.shape, dtype=np.int32),
    )
    write_point_cloud_ply(ply_path, cloud["points"], cloud["features"], sampled_labels)
    save_preview(preview_path, frame, cloud, max_plot_points=config.max_plot_points)

    metadata.update({
        "input": os.path.abspath(config.sequence_npz),
        "frame_shape": list(frame.shape),
        "number_of_points": int(cloud["points"].shape[0]),
        "point_dimension": int(cloud["points"].shape[1]),
        "feature_names": ["normalized_intensity", "normalized_gradient_magnitude"],
        "sampling": config.point_sampling,
        "requested_num_points": int(config.num_points),
        "retain_label_points": bool(config.retain_label_points),
        "sampled_label_counts": (
            {str(int(value)): int(np.sum(sampled_labels == value)) for value in np.unique(sampled_labels)}
            if sampled_labels is not None else {}
        ),
    })
    with open(metadata_path, "w") as stream:
        json.dump(metadata, stream, indent=2)

    print("Cropped frame shape:", frame.shape)
    print("Point cloud shape:", cloud["points"].shape, "features:", cloud["features"].shape)
    print("Saved:", npz_path)
    print("Saved:", ply_path)
    print("Saved:", preview_path)
    print("Saved:", metadata_path)
    return npz_path, ply_path, preview_path, metadata_path


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_npz", required=True)
    parser.add_argument("--output_dir", default="./pointcloud_previews")
    parser.add_argument("--frame_index", type=int, default=0, help="0-based frame index.")
    parser.add_argument("--registration_dim", type=int, default=2, choices=[2, 3])
    parser.add_argument("--slice_index", type=int, default=None)
    parser.add_argument("--num_points", type=int, default=1024)
    parser.add_argument(
        "--point_sampling", default="gradient", choices=["gradient", "uniform", "dense"]
    )
    parser.add_argument("--retain_label_points", action="store_true")
    parser.add_argument("--max_plot_points", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    return parser


if __name__ == "__main__":
    preview_conversion(build_parser().parse_args())

