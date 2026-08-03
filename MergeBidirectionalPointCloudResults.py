"""Merge ED->ES and ES->ED PointODE runs into one anchored cardiac cycle.

The two registrations are optimized independently.  ED and ES predictions are
kept only for endpoint quality control; the merged sequence always uses the
observed image and ground-truth label at both anchor frames.
"""

import argparse
import csv
import glob
import os
import re

import imageio.v2 as imageio
import nibabel as nib
import numpy as np
from scipy import ndimage

from GaussianSplattingCorrection import derive_topology_uncertainty, topology_error_score
from SequentialRegistration import dice_score, load_preprocessed_sequence, mean_contour_distance
from TopologyConstrainedGaussianSplatting import (
    LABEL_VALUES,
    correct_gaussian_sequence,
    save_gaussian_topology_metrics,
)
from Utils import save_nii
from VisualizePointCloud4D import (
    _intensity_limits,
    extract_slice,
    render_comparison_frame,
    resolve_slice_index,
)


def cyclic_interval(start, stop, frame_count):
    """Return inclusive forward indices from start to stop on a cyclic sequence."""
    start = int(start)
    stop = int(stop)
    frame_count = int(frame_count)
    if frame_count < 2:
        raise ValueError("frame_count must be at least 2.")
    output = [start]
    while output[-1] != stop:
        output.append((output[-1] + 1) % frame_count)
        if len(output) > frame_count:
            raise RuntimeError("Could not construct cyclic interval from %d to %d." % (start, stop))
    return np.asarray(output, dtype=np.int32)


def _numbered_paths(directory, prefix):
    paths = glob.glob(os.path.join(directory, "%s_t*.nii.gz" % prefix))

    def number(path):
        match = re.search(r"_t(\d+)\.nii\.gz$", os.path.basename(path))
        return int(match.group(1)) if match else -1

    return sorted(paths, key=number)


def _load_nifti(path):
    return np.asarray(nib.load(path).get_fdata())


def load_direction_result(result_dir):
    indices_path = os.path.join(result_dir, "selected_frame_indices.txt")
    labels_path = os.path.join(result_dir, "warped_labels_sequence.nii.gz")
    if not os.path.exists(indices_path):
        raise FileNotFoundError("Missing selected_frame_indices.txt in %s." % result_dir)
    if not os.path.exists(labels_path):
        raise FileNotFoundError("Missing warped_labels_sequence.nii.gz in %s." % result_dir)

    selected = np.loadtxt(indices_path, dtype=np.int32).reshape(-1)
    if selected.size < 2:
        raise ValueError("Expected at least two selected frame indices in %s." % indices_path)
    if np.unique(selected).size != selected.size:
        raise ValueError("Direction contains duplicate selected indices: %s" % selected.tolist())

    warped_paths = _numbered_paths(result_dir, "warped")
    expected = selected.size - 1
    if len(warped_paths) != expected:
        raise ValueError(
            "Expected %d warped frames for %s, found %d."
            % (expected, selected.tolist(), len(warped_paths))
        )
    warped = np.stack([_load_nifti(path) for path in warped_paths], axis=0).astype(np.float32)
    propagated = _load_nifti(labels_path).astype(np.int16)
    if propagated.shape[0] != expected:
        raise ValueError(
            "Expected %d propagated labels in %s, got shape %s."
            % (expected, labels_path, propagated.shape)
        )
    if propagated.shape != warped.shape:
        raise ValueError(
            "Warped image shape %s and propagated label shape %s differ in %s."
            % (warped.shape, propagated.shape, result_dir)
        )

    image_map = {int(frame): warped[i] for i, frame in enumerate(selected[1:])}
    label_map = {int(frame): propagated[i] for i, frame in enumerate(selected[1:])}
    position_map = {int(frame): i + 1 for i, frame in enumerate(selected[1:])}
    return {
        "result_dir": os.path.abspath(result_dir),
        "selected": selected,
        "warped": warped,
        "propagated": propagated,
        "image_map": image_map,
        "label_map": label_map,
        "position_map": position_map,
    }


def _validate_direction(name, result, expected_indices):
    actual = result["selected"]
    if not np.array_equal(actual, expected_indices):
        raise ValueError(
            "%s selected indices do not match the required forward interval.\n"
            "Expected: %s\nActual:   %s"
            % (name, expected_indices.tolist(), actual.tolist())
        )


def _centroid(mask, spacing):
    coordinates = np.argwhere(mask)
    if coordinates.size == 0:
        return np.full(mask.ndim, np.nan, dtype=np.float64)
    return coordinates.mean(axis=0) * np.asarray(spacing[: mask.ndim], dtype=np.float64)


def _safe_ncc(first, second):
    first = np.asarray(first, dtype=np.float64).reshape(-1)
    second = np.asarray(second, dtype=np.float64).reshape(-1)
    first -= first.mean()
    second -= second.mean()
    denominator = np.sqrt(np.sum(first * first) * np.sum(second * second))
    return float(np.sum(first * second) / denominator) if denominator > 1e-12 else np.nan


def save_endpoint_metrics(
        output_dir, directions, target_sequence, labels, voxel_spacing, eval_labels):
    path = os.path.join(output_dir, "endpoint_metrics.csv")
    fieldnames = [
        "direction", "source_frame", "target_frame", "label", "dice",
        "mcd_vox", "mcd_mm", "image_mae", "image_rmse", "image_ncc",
    ]
    rows = []
    for direction_name, result in directions:
        target_index = int(result["selected"][-1])
        predicted_image = result["warped"][-1]
        target_image = target_sequence[target_index]
        difference = predicted_image.astype(np.float64) - target_image.astype(np.float64)
        image_metrics = {
            "image_mae": float(np.mean(np.abs(difference))),
            "image_rmse": float(np.sqrt(np.mean(difference * difference))),
            "image_ncc": _safe_ncc(predicted_image, target_image),
        }
        predicted_label = result["propagated"][-1]
        target_label = labels[target_index]
        for label in eval_labels:
            row = {
                "direction": direction_name,
                "source_frame": int(result["selected"][0]),
                "target_frame": target_index,
                "label": int(label),
                "dice": dice_score(predicted_label, target_label, label),
                "mcd_vox": mean_contour_distance(predicted_label, target_label, label),
                "mcd_mm": mean_contour_distance(
                    predicted_label, target_label, label, spacing=voxel_spacing
                ),
            }
            row.update(image_metrics)
            rows.append(row)
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path, rows


def save_transition_qc(
        output_dir, merged_labels, anchors, voxel_spacing, eval_labels,
        filename="temporal_transition_qc.csv"):
    path = os.path.join(output_dir, filename)
    fieldnames = [
        "from_frame", "to_frame", "crosses_anchor", "label", "temporal_dice",
        "from_volume_mm3", "to_volume_mm3", "relative_volume_change",
        "centroid_shift_mm",
    ]
    rows = []
    voxel_volume = float(np.prod(voxel_spacing))
    frame_count = merged_labels.shape[0]
    anchor_set = set(int(value) for value in anchors)
    for frame_from in range(frame_count):
        frame_to = (frame_from + 1) % frame_count
        for label in eval_labels:
            first = merged_labels[frame_from] == label
            second = merged_labels[frame_to] == label
            first_volume = float(first.sum()) * voxel_volume
            second_volume = float(second.sum()) * voxel_volume
            first_centroid = _centroid(first, voxel_spacing)
            second_centroid = _centroid(second, voxel_spacing)
            centroid_shift = (
                float(np.linalg.norm(second_centroid - first_centroid))
                if np.all(np.isfinite(first_centroid)) and np.all(np.isfinite(second_centroid))
                else np.nan
            )
            rows.append({
                "from_frame": frame_from,
                "to_frame": frame_to,
                "crosses_anchor": int(frame_from in anchor_set or frame_to in anchor_set),
                "label": int(label),
                "temporal_dice": dice_score(first.astype(np.int16), second.astype(np.int16), 1),
                "from_volume_mm3": first_volume,
                "to_volume_mm3": second_volume,
                "relative_volume_change": abs(second_volume - first_volume) / max(first_volume, voxel_volume),
                "centroid_shift_mm": centroid_shift,
            })
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path, rows


def save_topology_qc(
        output_dir, merged_labels, manifest_rows, eval_labels,
        filename="topology_qc.csv"):
    path = os.path.join(output_dir, filename)
    fieldnames = [
        "frame_index", "role", "direction", "foreground_slices",
        "valid_foreground_slices", "valid_foreground_fraction",
        "mean_topology_error", "max_topology_error",
    ] + ["label_%d_components_3d" % int(label) for label in eval_labels]
    rows = []
    manifest_by_frame = {int(row["frame_index"]): row for row in manifest_rows}
    for frame_index, label_volume in enumerate(merged_labels):
        _, slice_rows = derive_topology_uncertainty(label_volume)
        foreground_rows = [
            row for row in slice_rows if np.any(label_volume[:, :, int(row["slice"])] > 0)
        ]
        errors = [topology_error_score(row) for row in foreground_rows]
        valid = sum(int(row["topology_ok"]) for row in foreground_rows)
        manifest = manifest_by_frame[frame_index]
        row = {
            "frame_index": frame_index,
            "role": manifest["role"],
            "direction": manifest["direction"],
            "foreground_slices": len(foreground_rows),
            "valid_foreground_slices": valid,
            "valid_foreground_fraction": valid / max(len(foreground_rows), 1),
            "mean_topology_error": float(np.mean(errors)) if errors else 0.0,
            "max_topology_error": int(max(errors)) if errors else 0,
        }
        for label in eval_labels:
            _, components = ndimage.label(label_volume == label)
            row["label_%d_components_3d" % int(label)] = int(components)
        rows.append(row)
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path, rows


def save_merged_pointcloud_topology(
        output_dir, manifest_rows, ed_result, es_result, ed_index, es_index):
    """Re-index the two GUDHI diagnostics onto original cardiac frame indices."""
    feature_fields = [
        "frame", "homology_dimension", "feature_count", "essential_count",
        "total_persistence", "max_persistence", "persistence_entropy",
        "bottleneck_to_previous", "bottleneck_to_source", "bottleneck_to_target",
    ]
    sources = {}
    for name, result in (("ED_to_ES", ed_result), ("ES_to_ED", es_result)):
        feature_path = os.path.join(result["result_dir"], "pointcloud_topology_features.csv")
        uncertainty_path = os.path.join(
            result["result_dir"], "pointcloud_topology_uncertainty.csv"
        )
        if not os.path.exists(feature_path) or not os.path.exists(uncertainty_path):
            return None, None
        with open(feature_path, newline="") as stream:
            feature_rows = list(csv.DictReader(stream))
        feature_by_frame = {}
        for row in feature_rows:
            feature_by_frame.setdefault(int(row["frame"]), []).append(row)
        with open(uncertainty_path, newline="") as stream:
            uncertainty_rows = list(csv.DictReader(stream))
        uncertainty_by_frame = {
            int(float(row["frame"])): float(row["uncertainty_score"])
            for row in uncertainty_rows
        }
        sources[name] = (feature_by_frame, uncertainty_by_frame)

    merged_features = []
    merged_uncertainty = []
    for manifest in manifest_rows:
        frame_index = int(manifest["frame_index"])
        if frame_index == ed_index:
            direction, local_frame = "ED_to_ES", 0
        elif frame_index == es_index:
            direction, local_frame = "ES_to_ED", 0
        else:
            direction = manifest["direction"]
            local_frame = int(manifest["result_local_index"])
        feature_by_frame, uncertainty_by_frame = sources[direction]
        for source_row in feature_by_frame.get(local_frame, []):
            merged_features.append({
                "frame_index": frame_index,
                "role": manifest["role"],
                "direction": direction,
                "local_frame": local_frame,
                **{field: source_row[field] for field in feature_fields[1:]},
            })
        merged_uncertainty.append({
            "frame_index": frame_index,
            "role": manifest["role"],
            "direction": direction,
            "local_frame": local_frame,
            "uncertainty_score": uncertainty_by_frame.get(local_frame, np.nan),
        })

    feature_path = os.path.join(output_dir, "merged_pointcloud_topology_features.csv")
    feature_output_fields = [
        "frame_index", "role", "direction", "local_frame"
    ] + feature_fields[1:]
    with open(feature_path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=feature_output_fields)
        writer.writeheader()
        writer.writerows(merged_features)
    uncertainty_path = os.path.join(
        output_dir, "merged_pointcloud_topology_uncertainty.csv"
    )
    with open(uncertainty_path, "w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "frame_index", "role", "direction", "local_frame", "uncertainty_score"
            ],
        )
        writer.writeheader()
        writer.writerows(merged_uncertainty)
    return feature_path, uncertainty_path


def save_bidirectional_gif(
        output, target, predicted, propagated_labels, labels, label_available,
        manifest_rows, slice_axis="z", slice_index=None, duration=0.35,
        overlay_alpha=0.45, contour_only=False,
        predicted_name="bidirectional merge", label_name="anchored propagated"):
    axis, resolved_slice = resolve_slice_index(
        propagated_labels, predicted.shape[1:], slice_axis=slice_axis, slice_index=slice_index
    )
    limits = _intensity_limits(target, predicted)
    error = np.abs(predicted.astype(np.float32) - target.astype(np.float32))
    finite_error = error[np.isfinite(error)]
    error_limit = max(float(np.percentile(finite_error, 99)) if finite_error.size else 1.0, 1e-6)
    frames = []
    for frame_index in range(predicted.shape[0]):
        manifest = manifest_rows[frame_index]
        context = manifest["role"] if manifest["role"].startswith("anchor") else manifest["direction"]
        fixed_label = labels[frame_index] if label_available[frame_index] else None
        frames.append(render_comparison_frame(
            extract_slice(target[frame_index], axis, resolved_slice),
            extract_slice(predicted[frame_index], axis, resolved_slice),
            extract_slice(propagated_labels[frame_index], axis, resolved_slice),
            None if fixed_label is None else extract_slice(fixed_label, axis, resolved_slice),
            frame_number=frame_index + 1,
            original_index=frame_index,
            intensity_limits=limits,
            error_limit=error_limit,
            overlay_alpha=overlay_alpha,
            contour_only=contour_only,
            predicted_name=predicted_name,
            label_name=label_name,
            frame_context=context,
        ))
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    imageio.mimsave(output, frames, duration=duration, loop=0)
    return output, len(frames), resolved_slice


def merge_bidirectional_results(
        sequence_npz, ed_to_es_dir, es_to_ed_dir, output_dir,
        eval_labels=(1, 2, 3), save_gif=True, gif_name="bidirectional_label_propagation.gif",
        slice_axis="z", slice_index=None, gif_duration=0.35,
        overlay_alpha=0.45, contour_only=False,
        gaussian_splatting=True,
        gaussian_gif_name="bidirectional_gaussian_label_propagation.gif",
        gaussian_sigmas=(0.6, 0.9, 1.2),
        gaussian_max_volume_change=0.25,
        gaussian_min_invalid_dice=0.70,
        gaussian_min_valid_dice=0.90,
        gaussian_min_smoothing_improvement=0.02):
    sequence, metadata = load_preprocessed_sequence(sequence_npz)
    labels = metadata.get("labels")
    label_available = metadata.get("label_available")
    if labels is None or label_available is None:
        raise ValueError("The preprocessed NPZ must contain ED/ES labels.")
    frame_count = sequence.shape[0]
    ed_index = int(metadata.get("ed_frame_index0", -1))
    es_index = int(metadata.get("es_frame_index0", -1))
    if not (0 <= ed_index < frame_count and 0 <= es_index < frame_count):
        raise ValueError("Invalid ED/ES metadata: ED=%d ES=%d." % (ed_index, es_index))
    if not label_available[ed_index] or not label_available[es_index]:
        raise ValueError("Both ED and ES ground-truth labels are required as merge anchors.")

    ed_result = load_direction_result(ed_to_es_dir)
    es_result = load_direction_result(es_to_ed_dir)
    ed_interval = cyclic_interval(ed_index, es_index, frame_count)
    es_interval = cyclic_interval(es_index, ed_index, frame_count)
    _validate_direction("ED->ES", ed_result, ed_interval)
    _validate_direction("ES->ED", es_result, es_interval)

    predicted = np.empty_like(sequence, dtype=np.float32)
    propagated = np.empty_like(labels, dtype=np.int16)
    manifest_rows = []
    ed_frames = set(int(value) for value in ed_interval[1:-1])
    es_frames = set(int(value) for value in es_interval[1:-1])
    for frame_index in range(frame_count):
        if frame_index == ed_index:
            predicted[frame_index] = sequence[frame_index]
            propagated[frame_index] = labels[frame_index]
            manifest_rows.append({
                "frame_index": frame_index, "role": "anchor_ed", "direction": "anchor",
                "image_source": "observed", "label_source": "ground_truth",
                "result_local_index": "", "result_dir": "",
            })
        elif frame_index == es_index:
            predicted[frame_index] = sequence[frame_index]
            propagated[frame_index] = labels[frame_index]
            manifest_rows.append({
                "frame_index": frame_index, "role": "anchor_es", "direction": "anchor",
                "image_source": "observed", "label_source": "ground_truth",
                "result_local_index": "", "result_dir": "",
            })
        else:
            if frame_index in ed_frames:
                direction_name, result = "ED_to_ES", ed_result
            elif frame_index in es_frames:
                direction_name, result = "ES_to_ED", es_result
            else:
                raise RuntimeError("Frame %d was not covered by either direction." % frame_index)
            predicted[frame_index] = result["image_map"][frame_index]
            propagated[frame_index] = result["label_map"][frame_index]
            local_index = int(result["position_map"][frame_index])
            manifest_rows.append({
                "frame_index": frame_index, "role": "propagated", "direction": direction_name,
                "image_source": "warped_t%03d.nii.gz" % local_index,
                "label_source": "warped_labels_sequence[%d]" % (local_index - 1),
                "result_local_index": local_index, "result_dir": result["result_dir"],
            })

    os.makedirs(output_dir, exist_ok=True)
    save_nii(sequence.astype(np.float32), os.path.join(output_dir, "merged_target_sequence.nii.gz"))
    save_nii(predicted, os.path.join(output_dir, "merged_predicted_sequence.nii.gz"))
    save_nii(propagated, os.path.join(output_dir, "merged_labels_sequence.nii.gz"))
    np.savetxt(
        os.path.join(output_dir, "merged_frame_indices.txt"),
        np.arange(frame_count, dtype=np.int32), fmt="%d",
    )
    manifest_path = os.path.join(output_dir, "merge_manifest.csv")
    with open(manifest_path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    voxel_spacing = metadata.get("voxel_spacing")
    if voxel_spacing is None:
        voxel_spacing = np.ones(sequence.ndim - 1, dtype=np.float32)
    voxel_spacing = tuple(float(value) for value in np.asarray(voxel_spacing).reshape(-1)[:3])
    directions = [
        ("ED_to_ES", ed_result),
        ("ES_to_ED", es_result),
    ]
    endpoint_path, endpoint_rows = save_endpoint_metrics(
        output_dir, directions, sequence, labels, voxel_spacing, eval_labels
    )
    transition_path, transition_rows = save_transition_qc(
        output_dir, propagated, (ed_index, es_index), voxel_spacing, eval_labels
    )
    topology_path, topology_rows = save_topology_qc(
        output_dir, propagated, manifest_rows, eval_labels
    )
    pointcloud_topology_path, pointcloud_uncertainty_path = save_merged_pointcloud_topology(
        output_dir, manifest_rows, ed_result, es_result, ed_index, es_index
    )

    gaussian_labels = None
    gaussian_metrics_rows = []
    gaussian_labels_path = None
    gaussian_probabilities_path = None
    gaussian_metrics_path = None
    gaussian_transition_path = None
    gaussian_topology_path = None
    gaussian_gif_path = None
    if gaussian_splatting:
        gaussian_labels, gaussian_probabilities, gaussian_metrics_rows = (
            correct_gaussian_sequence(
                propagated,
                anchor_indices=(ed_index, es_index),
                sigma_candidates=gaussian_sigmas,
                max_volume_change=gaussian_max_volume_change,
                min_invalid_dice=gaussian_min_invalid_dice,
                min_valid_dice=gaussian_min_valid_dice,
                min_smoothing_improvement=gaussian_min_smoothing_improvement,
            )
        )
        gaussian_labels_path = os.path.join(
            output_dir, "gaussian_topology_corrected_labels_sequence.nii.gz"
        )
        save_nii(gaussian_labels.astype(np.int16), gaussian_labels_path)
        save_nii(
            gaussian_labels.astype(np.int16),
            os.path.join(output_dir, "final_labels_sequence.nii.gz"),
        )
        gaussian_probabilities_path = os.path.join(
            output_dir, "gaussian_label_probabilities.npz"
        )
        np.savez_compressed(
            gaussian_probabilities_path,
            probabilities=gaussian_probabilities.astype(np.float32),
            labels=np.asarray(LABEL_VALUES, dtype=np.int16),
        )
        gaussian_metrics_path = save_gaussian_topology_metrics(
            os.path.join(output_dir, "gaussian_splat_topology_metrics.csv"),
            gaussian_metrics_rows,
        )
        gaussian_transition_path, _ = save_transition_qc(
            output_dir,
            gaussian_labels,
            (ed_index, es_index),
            voxel_spacing,
            eval_labels,
            filename="gaussian_temporal_transition_qc.csv",
        )
        gaussian_topology_path, _ = save_topology_qc(
            output_dir,
            gaussian_labels,
            manifest_rows,
            eval_labels,
            filename="gaussian_topology_qc.csv",
        )
    else:
        # In raw-only evaluation mode, keep a stable final-output alias without
        # changing the propagated labels.
        save_nii(
            propagated.astype(np.int16),
            os.path.join(output_dir, "final_labels_sequence.nii.gz"),
        )

    gif_path = None
    if save_gif:
        gif_path = os.path.join(output_dir, gif_name)
        save_bidirectional_gif(
            gif_path, sequence, predicted, propagated, labels, label_available,
            manifest_rows, slice_axis=slice_axis, slice_index=slice_index,
            duration=gif_duration, overlay_alpha=overlay_alpha,
            contour_only=contour_only,
        )
        if gaussian_labels is not None:
            gaussian_gif_path = os.path.join(output_dir, gaussian_gif_name)
            save_bidirectional_gif(
                gaussian_gif_path,
                sequence,
                predicted,
                gaussian_labels,
                labels,
                label_available,
                manifest_rows,
                slice_axis=slice_axis,
                slice_index=slice_index,
                duration=gif_duration,
                overlay_alpha=overlay_alpha,
                contour_only=contour_only,
                label_name="Gaussian + topology corrected",
            )
    return {
        "patient_id": metadata["patient_id"],
        "ed_index": ed_index,
        "es_index": es_index,
        "predicted": predicted,
        "propagated_labels": propagated,
        "manifest": manifest_rows,
        "endpoint_metrics": endpoint_rows,
        "transition_metrics": transition_rows,
        "topology_metrics": topology_rows,
        "manifest_path": manifest_path,
        "endpoint_path": endpoint_path,
        "transition_path": transition_path,
        "topology_path": topology_path,
        "pointcloud_topology_path": pointcloud_topology_path,
        "pointcloud_uncertainty_path": pointcloud_uncertainty_path,
        "gaussian_labels": gaussian_labels,
        "gaussian_metrics": gaussian_metrics_rows,
        "gaussian_labels_path": gaussian_labels_path,
        "gaussian_probabilities_path": gaussian_probabilities_path,
        "gaussian_metrics_path": gaussian_metrics_path,
        "gaussian_transition_path": gaussian_transition_path,
        "gaussian_topology_path": gaussian_topology_path,
        "gaussian_gif_path": gaussian_gif_path,
        "gif_path": gif_path,
    }


def build_parser():
    parser = argparse.ArgumentParser(
        description="Merge independent ED->ES and ES->ED PointODE runs into one cardiac cycle."
    )
    parser.add_argument("--sequence_npz", required=True)
    parser.add_argument("--ed_to_es_dir", required=True)
    parser.add_argument("--es_to_ed_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--eval_labels", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--gif_name", default="bidirectional_label_propagation.gif")
    parser.add_argument("--no_gif", action="store_true")
    parser.add_argument("--slice_axis", choices=["x", "y", "z"], default="z")
    parser.add_argument("--slice_index", type=int, default=None)
    parser.add_argument("--gif_duration", type=float, default=0.35)
    parser.add_argument("--overlay_alpha", type=float, default=0.45)
    parser.add_argument("--contour_only", action="store_true")
    parser.add_argument(
        "--no_gaussian_splatting", action="store_false", dest="gaussian_splatting"
    )
    parser.set_defaults(gaussian_splatting=True)
    parser.add_argument(
        "--gaussian_gif_name", default="bidirectional_gaussian_label_propagation.gif"
    )
    parser.add_argument(
        "--gaussian_sigmas", type=float, nargs="+", default=[0.6, 0.9, 1.2]
    )
    parser.add_argument("--gaussian_max_volume_change", type=float, default=0.25)
    parser.add_argument("--gaussian_min_invalid_dice", type=float, default=0.70)
    parser.add_argument("--gaussian_min_valid_dice", type=float, default=0.90)
    parser.add_argument("--gaussian_min_smoothing_improvement", type=float, default=0.02)
    return parser


def main(config):
    result = merge_bidirectional_results(
        sequence_npz=config.sequence_npz,
        ed_to_es_dir=config.ed_to_es_dir,
        es_to_ed_dir=config.es_to_ed_dir,
        output_dir=config.output_dir,
        eval_labels=config.eval_labels,
        save_gif=not config.no_gif,
        gif_name=config.gif_name,
        slice_axis=config.slice_axis,
        slice_index=config.slice_index,
        gif_duration=config.gif_duration,
        overlay_alpha=config.overlay_alpha,
        contour_only=config.contour_only,
        gaussian_splatting=config.gaussian_splatting,
        gaussian_gif_name=config.gaussian_gif_name,
        gaussian_sigmas=config.gaussian_sigmas,
        gaussian_max_volume_change=config.gaussian_max_volume_change,
        gaussian_min_invalid_dice=config.gaussian_min_invalid_dice,
        gaussian_min_valid_dice=config.gaussian_min_valid_dice,
        gaussian_min_smoothing_improvement=config.gaussian_min_smoothing_improvement,
    )
    print("---Bidirectional merge for %s---" % result["patient_id"])
    print("ED anchor: %d | ES anchor: %d" % (result["ed_index"], result["es_index"]))
    print("Merged frames: %d" % result["predicted"].shape[0])
    for direction in ("ED_to_ES", "ES_to_ED"):
        rows = [row for row in result["endpoint_metrics"] if row["direction"] == direction]
        print(
            "%s endpoint | mean Dice %.4f | mean MCD %.4f mm | image NCC %.4f"
            % (
                direction,
                np.nanmean([row["dice"] for row in rows]),
                np.nanmean([row["mcd_mm"] for row in rows]),
                np.nanmean([row["image_ncc"] for row in rows]),
            )
        )
    seam_rows = [row for row in result["transition_metrics"] if row["crosses_anchor"]]
    print(
        "Anchor seam QC | max volume change %.3f | max centroid shift %.3f mm"
        % (
            np.nanmax([row["relative_volume_change"] for row in seam_rows]),
            np.nanmax([row["centroid_shift_mm"] for row in seam_rows]),
        )
    )
    print("Endpoint metrics: %s" % result["endpoint_path"])
    print("Temporal QC: %s" % result["transition_path"])
    print("Topology QC: %s" % result["topology_path"])
    if result["pointcloud_topology_path"] is not None:
        print("Merged GUDHI topology: %s" % result["pointcloud_topology_path"])
        print("Merged GUDHI uncertainty: %s" % result["pointcloud_uncertainty_path"])
    if result["gaussian_labels_path"] is not None:
        non_anchor_rows = [
            row for row in result["gaussian_metrics"] if not row["is_anchor"]
        ]
        improved = sum(row["topology_score_after"] < row["topology_score_before"] for row in non_anchor_rows)
        changed = sum(row["changed_voxels"] > 0 for row in non_anchor_rows)
        before_error = sum(row["topology_score_before"] for row in non_anchor_rows)
        after_error = sum(row["topology_score_after"] for row in non_anchor_rows)
        unresolved = sum(row["topology_score_after"] > 0 for row in non_anchor_rows)
        print(
            "Gaussian topology correction | changed slices %d | improved slices %d | "
            "topology score %d -> %d | unresolved slices %d"
            % (changed, improved, before_error, after_error, unresolved)
        )
        print("Final corrected labels: %s" % result["gaussian_labels_path"])
        print("Gaussian topology metrics: %s" % result["gaussian_metrics_path"])
    if result["gif_path"] is not None:
        print("Label propagation GIF: %s" % result["gif_path"])
    if result["gaussian_gif_path"] is not None:
        print("Gaussian-corrected GIF: %s" % result["gaussian_gif_path"])
    print("---Results saved: %s---" % config.output_dir)


if __name__ == "__main__":
    main(build_parser().parse_args())
