"""Conservative dense Gaussian label splatting with cardiac topology repair.

Every labelled voxel is treated as an isotropic Gaussian primitive.  On a
regular grid this dense splat is exactly a Gaussian convolution of each class
indicator.  Candidates are reconstructed from the smoothed class densities,
then accepted only when topology improves (or remains valid while boundaries
become smoother) under overlap and per-class volume constraints.
"""

import argparse
import csv
import os

import nibabel as nib
import numpy as np
from scipy import ndimage

from GaussianSplattingCorrection import topology_error_score
from SectorCorrectNODEOLabels import (
    BG4,
    LV_LABEL,
    MYO_LABEL,
    RV_LABEL,
    main_component,
    topology_metrics,
)
from LabelSliceSupport import labelled_slice_mask, restrict_labels_to_slices


LABEL_VALUES = (0, RV_LABEL, MYO_LABEL, LV_LABEL)


def dense_gaussian_label_probabilities(label_slice, sigma, label_values=LABEL_VALUES):
    """Splat every voxel into per-class densities and normalize probabilities."""
    label_slice = np.asarray(label_slice, dtype=np.int16)
    densities = []
    for label in label_values:
        density = ndimage.gaussian_filter(
            (label_slice == label).astype(np.float32),
            sigma=float(sigma),
            mode="nearest",
        )
        densities.append(density)
    densities = np.stack(densities, axis=-1)
    probabilities = densities / np.maximum(densities.sum(axis=-1, keepdims=True), 1e-8)
    return probabilities.astype(np.float32)


def _top_k_mask(score, count, allowed):
    allowed = np.asarray(allowed, dtype=bool)
    coordinates = np.argwhere(allowed)
    output = np.zeros(allowed.shape, dtype=bool)
    if count <= 0 or coordinates.size == 0:
        return output
    count = min(int(count), coordinates.shape[0])
    values = np.asarray(score)[allowed]
    order = np.argsort(values, kind="mergesort")[-count:]
    keep = coordinates[order]
    output[keep[:, 0], keep[:, 1]] = True
    return output


def _repair_disk(mask, reference, allowed):
    repaired = main_component(np.logical_and(mask, allowed), reference=reference)
    repaired = ndimage.binary_fill_holes(repaired, structure=BG4)
    return np.logical_and(repaired, allowed)


def _area_matched_disk(score, target_count, allowed, reference):
    if target_count <= 0:
        return np.zeros_like(allowed, dtype=bool)
    best = None
    best_key = None
    for multiplier in np.linspace(0.75, 1.25, 11):
        seed_count = max(1, int(round(target_count * float(multiplier))))
        seed = _top_k_mask(score, seed_count, allowed)
        repaired = _repair_disk(seed, reference=reference, allowed=allowed)
        overlap = int(np.logical_and(repaired, reference).sum())
        key = (abs(int(repaired.sum()) - int(target_count)), -overlap)
        if best_key is None or key < best_key:
            best = repaired
            best_key = key
    return best


def reconstruct_cardiac_topology(raw_slice, probabilities, sigma):
    """Rebuild RV and the LV/MYO complex from Gaussian class densities."""
    raw_slice = np.asarray(raw_slice, dtype=np.int16)
    radius = max(2, int(np.ceil(3.0 * float(sigma))))
    structure = ndimage.generate_binary_structure(2, 2)

    raw_myo = raw_slice == MYO_LABEL
    raw_lv = raw_slice == LV_LABEL
    raw_epi = np.logical_or(raw_myo, raw_lv)
    epi = np.zeros_like(raw_epi, dtype=bool)
    lv = np.zeros_like(raw_epi, dtype=bool)
    if np.any(raw_epi):
        epi_allowed = ndimage.binary_dilation(
            raw_epi, structure=structure, iterations=radius
        )
        epi_score = probabilities[..., MYO_LABEL] + probabilities[..., LV_LABEL]
        epi = _area_matched_disk(
            epi_score, int(raw_epi.sum()), epi_allowed, reference=raw_epi
        )
        if np.any(raw_lv):
            lv_allowed = ndimage.binary_erosion(epi, structure=structure, iterations=1)
            if int(lv_allowed.sum()) < max(1, int(raw_lv.sum() * 0.75)):
                lv_allowed = epi.copy()
            lv = _area_matched_disk(
                probabilities[..., LV_LABEL],
                int(raw_lv.sum()),
                lv_allowed,
                reference=raw_lv,
            )
            lv = np.logical_and(lv, epi)
        myo = np.logical_and(epi, ~lv) if np.any(raw_myo) else np.zeros_like(epi)
    else:
        myo = np.zeros_like(raw_epi, dtype=bool)

    raw_rv = raw_slice == RV_LABEL
    rv = np.zeros_like(raw_rv, dtype=bool)
    if np.any(raw_rv):
        rv_allowed = np.logical_and(
            ndimage.binary_dilation(raw_rv, structure=structure, iterations=radius),
            ~epi,
        )
        rv = _area_matched_disk(
            probabilities[..., RV_LABEL],
            int(raw_rv.sum()),
            rv_allowed,
            reference=raw_rv,
        )
        rv = np.logical_and(rv, ~epi)

    output = np.zeros(raw_slice.shape, dtype=np.int16)
    output[rv] = RV_LABEL
    output[lv] = LV_LABEL
    output[myo] = MYO_LABEL
    return output


def _mask_dice(first, second):
    first = np.asarray(first, dtype=bool)
    second = np.asarray(second, dtype=bool)
    denominator = int(first.sum()) + int(second.sum())
    return 1.0 if denominator == 0 else 2.0 * np.logical_and(first, second).sum() / denominator


def _boundary_roughness(label_slice):
    values = []
    structure = ndimage.generate_binary_structure(2, 1)
    for label in (RV_LABEL, MYO_LABEL, LV_LABEL):
        mask = label_slice == label
        area = int(mask.sum())
        if area == 0:
            continue
        boundary = np.logical_xor(mask, ndimage.binary_erosion(mask, structure=structure))
        values.append(float(boundary.sum() ** 2) / max(float(area), 1.0))
    return float(np.mean(values)) if values else 0.0


def _candidate_statistics(raw_slice, candidate):
    dice_values = []
    volume_changes = []
    counts = {}
    for label in (RV_LABEL, MYO_LABEL, LV_LABEL):
        raw_mask = raw_slice == label
        candidate_mask = candidate == label
        raw_count = int(raw_mask.sum())
        candidate_count = int(candidate_mask.sum())
        dice_values.append(_mask_dice(raw_mask, candidate_mask))
        volume_changes.append(abs(candidate_count - raw_count) / max(raw_count, 1))
        counts[label] = (raw_count, candidate_count)
    foreground_union = np.logical_or(raw_slice > 0, candidate > 0)
    changed_fraction = float(np.sum(raw_slice != candidate)) / max(int(foreground_union.sum()), 1)
    return {
        "mean_dice": float(np.mean(dice_values)),
        "min_dice": float(np.min(dice_values)),
        "max_volume_change": float(np.max(volume_changes)),
        "changed_fraction": changed_fraction,
        "counts": counts,
    }


def correct_gaussian_slice(
        raw_slice, sigma_candidates=(0.6, 0.9, 1.2),
        max_volume_change=0.25, min_invalid_dice=0.70,
        min_valid_dice=0.90, min_smoothing_improvement=0.02):
    raw_slice = np.asarray(raw_slice, dtype=np.int16)
    sigma_candidates = tuple(float(value) for value in sigma_candidates)
    if not sigma_candidates or min(sigma_candidates) <= 0:
        raise ValueError("sigma_candidates must contain positive values.")
    if not np.all(np.isin(raw_slice, LABEL_VALUES)):
        raise ValueError("Labels must be drawn from %s." % (LABEL_VALUES,))
    raw_metrics = topology_metrics(raw_slice)
    raw_score = topology_error_score(raw_metrics)
    raw_roughness = _boundary_roughness(raw_slice)
    if not np.any(raw_slice > 0):
        probabilities = dense_gaussian_label_probabilities(raw_slice, sigma_candidates[0])
        return raw_slice.copy(), probabilities, {
            "status": "empty", "sigma": 0.0, "topology_score_before": raw_score,
            "topology_score_after": raw_score, "changed_voxels": 0,
            "mean_dice_to_raw": 1.0, "min_dice_to_raw": 1.0,
            "max_volume_change": 0.0, "roughness_before": raw_roughness,
            "roughness_after": raw_roughness,
        }

    candidates = []
    for sigma in sigma_candidates:
        probabilities = dense_gaussian_label_probabilities(raw_slice, sigma)
        candidate = reconstruct_cardiac_topology(raw_slice, probabilities, sigma)
        metrics = topology_metrics(candidate)
        statistics = _candidate_statistics(raw_slice, candidate)
        candidates.append({
            "label": candidate,
            "probabilities": probabilities,
            "sigma": float(sigma),
            "metrics": metrics,
            "topology_score": topology_error_score(metrics),
            "roughness": _boundary_roughness(candidate),
            **statistics,
        })

    if raw_score > 0:
        eligible = [
            candidate for candidate in candidates
            if candidate["topology_score"] < raw_score
            and candidate["max_volume_change"] <= float(max_volume_change)
            and candidate["min_dice"] >= float(min_invalid_dice)
        ]
        status = "topology_improved"
        key = lambda value: (
            value["topology_score"], value["max_volume_change"],
            -value["mean_dice"], value["roughness"],
        )
    else:
        eligible = [
            candidate for candidate in candidates
            if candidate["topology_score"] == 0
            and candidate["max_volume_change"] <= min(float(max_volume_change), 0.10)
            and candidate["min_dice"] >= float(min_valid_dice)
            and candidate["roughness"]
            <= raw_roughness * (1.0 - float(min_smoothing_improvement))
        ]
        status = "valid_smoothed"
        key = lambda value: (value["roughness"], -value["mean_dice"])

    if eligible:
        selected = min(eligible, key=key)
        corrected = selected["label"]
        probabilities = selected["probabilities"]
        selected_metrics = selected["metrics"]
        statistics = selected
        sigma = selected["sigma"]
    else:
        corrected = raw_slice.copy()
        probabilities = np.eye(len(LABEL_VALUES), dtype=np.float32)[raw_slice]
        selected_metrics = raw_metrics
        statistics = {
            "mean_dice": 1.0, "min_dice": 1.0, "max_volume_change": 0.0,
            "roughness": raw_roughness,
        }
        sigma = 0.0
        status = "kept_raw_no_safe_candidate"

    row = {
        "status": status,
        "sigma": sigma,
        "topology_score_before": raw_score,
        "topology_score_after": topology_error_score(selected_metrics),
        "changed_voxels": int(np.sum(raw_slice != corrected)),
        "mean_dice_to_raw": statistics["mean_dice"],
        "min_dice_to_raw": statistics["min_dice"],
        "max_volume_change": statistics["max_volume_change"],
        "roughness_before": raw_roughness,
        "roughness_after": statistics["roughness"],
    }
    for key_name, value in raw_metrics.items():
        row["%s_before" % key_name] = value
    for key_name, value in selected_metrics.items():
        row["%s_after" % key_name] = value
    for label in (RV_LABEL, MYO_LABEL, LV_LABEL):
        row["label_%d_count_before" % label] = int(np.sum(raw_slice == label))
        row["label_%d_count_after" % label] = int(np.sum(corrected == label))
    return corrected.astype(np.int16), probabilities.astype(np.float32), row


def correct_gaussian_sequence(
        labels, anchor_indices=(), sigma_candidates=(0.6, 0.9, 1.2),
        max_volume_change=0.25, min_invalid_dice=0.70,
        min_valid_dice=0.90, min_smoothing_improvement=0.02,
        allowed_slices=None):
    labels = np.asarray(labels, dtype=np.int16)
    if labels.ndim != 4:
        raise ValueError("Expected labels with shape [T,X,Y,Z], got %s." % (labels.shape,))
    sigma_candidates = tuple(float(value) for value in sigma_candidates)
    if not sigma_candidates or min(sigma_candidates) <= 0:
        raise ValueError("sigma_candidates must contain positive values.")
    if not np.all(np.isin(labels, LABEL_VALUES)):
        raise ValueError("Labels must be drawn from %s." % (LABEL_VALUES,))
    anchor_indices = set(int(value) for value in anchor_indices)
    if allowed_slices is not None:
        allowed_slices = np.asarray(allowed_slices, dtype=bool).reshape(-1)
        if allowed_slices.size != labels.shape[3]:
            raise ValueError(
                "allowed_slices has length %d, expected %d."
                % (allowed_slices.size, labels.shape[3])
            )
        labels = restrict_labels_to_slices(labels, allowed_slices)
    corrected = labels.copy()
    probabilities = np.zeros(labels.shape + (len(LABEL_VALUES),), dtype=np.float32)
    rows = []
    for frame_index in range(labels.shape[0]):
        for slice_index in range(labels.shape[3]):
            if allowed_slices is not None and not allowed_slices[slice_index]:
                corrected[frame_index, :, :, slice_index] = 0
                probabilities[frame_index, :, :, slice_index, 0] = 1.0
                continue
            raw_slice = labels[frame_index, :, :, slice_index]
            if frame_index in anchor_indices:
                corrected_slice = raw_slice.copy()
                slice_probabilities = np.eye(len(LABEL_VALUES), dtype=np.float32)[raw_slice]
                metrics = topology_metrics(raw_slice)
                row = {
                    "status": "anchor_preserved", "sigma": 0.0,
                    "topology_score_before": topology_error_score(metrics),
                    "topology_score_after": topology_error_score(metrics),
                    "changed_voxels": 0, "mean_dice_to_raw": 1.0,
                    "min_dice_to_raw": 1.0, "max_volume_change": 0.0,
                    "roughness_before": _boundary_roughness(raw_slice),
                    "roughness_after": _boundary_roughness(raw_slice),
                }
                for key_name, value in metrics.items():
                    row["%s_before" % key_name] = value
                    row["%s_after" % key_name] = value
                for label in (RV_LABEL, MYO_LABEL, LV_LABEL):
                    count = int(np.sum(raw_slice == label))
                    row["label_%d_count_before" % label] = count
                    row["label_%d_count_after" % label] = count
            else:
                corrected_slice, slice_probabilities, row = correct_gaussian_slice(
                    raw_slice,
                    sigma_candidates=sigma_candidates,
                    max_volume_change=max_volume_change,
                    min_invalid_dice=min_invalid_dice,
                    min_valid_dice=min_valid_dice,
                    min_smoothing_improvement=min_smoothing_improvement,
                )
            corrected[frame_index, :, :, slice_index] = corrected_slice
            probabilities[frame_index, :, :, slice_index] = slice_probabilities
            rows.append({
                "frame_index": frame_index,
                "slice_index": slice_index,
                "is_anchor": int(frame_index in anchor_indices),
                **row,
            })
    return corrected, probabilities, rows


def save_gaussian_topology_metrics(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def apply_gaussian_to_direction_result(
        sequence_npz, result_dir, output_dir,
        sigma_candidates=(0.6, 0.9, 1.2), max_volume_change=0.25,
        min_invalid_dice=0.70, min_valid_dice=0.90,
        min_smoothing_improvement=0.02, eval_labels=(1, 2, 3),
        save_gif=True, gif_name="ed_to_es_gaussian_label_propagation.gif",
        slice_axis="z", slice_index=None, gif_duration=0.35,
        save_pointcloud_gif=True,
        pointcloud_gif_name="ed_to_es_gaussian_pointcloud_4d.gif",
        pointcloud_sampling="dense", pointcloud_num_points=0,
        pointcloud_point_size=0.45, pointcloud_point_alpha=0.60,
        pointcloud_elevation=24.0, pointcloud_azimuth=-58.0,
        labelled_slices_only=False):
    """Apply the safe Gaussian stage to an existing one-direction PointODE run."""
    from SequentialRegistration import (
        dice_score,
        load_preprocessed_sequence,
        mean_contour_distance,
    )
    from Utils import save_nii

    sequence, metadata = load_preprocessed_sequence(sequence_npz)
    labels = metadata.get("labels")
    label_available = metadata.get("label_available")
    if labels is None or label_available is None:
        raise ValueError("The preprocessed NPZ must contain source/target labels.")

    selected_path = os.path.join(result_dir, "selected_frame_indices.txt")
    propagated_path = os.path.join(result_dir, "warped_labels_sequence.nii.gz")
    if not os.path.exists(selected_path):
        raise FileNotFoundError("Missing %s." % selected_path)
    if not os.path.exists(propagated_path):
        raise FileNotFoundError("Missing %s." % propagated_path)
    selected = np.loadtxt(selected_path, dtype=np.int32).reshape(-1)
    propagated = np.asarray(nib.load(propagated_path).get_fdata()).astype(np.int16)
    if selected.size != propagated.shape[0] + 1:
        raise ValueError(
            "Expected selected indices to contain source + %d predictions, got %d."
            % (propagated.shape[0], selected.size)
        )
    source_index = int(selected[0])
    if source_index >= labels.shape[0] or not label_available[source_index]:
        raise ValueError("Source frame %d has no ground-truth label anchor." % source_index)
    if propagated.shape[1:] != labels.shape[1:]:
        raise ValueError(
            "Propagated label shape %s does not match NPZ labels %s."
            % (propagated.shape[1:], labels.shape[1:])
        )

    allowed_slices = None
    if labelled_slices_only:
        allowed_slices = labelled_slice_mask(labels[source_index])
        propagated = restrict_labels_to_slices(propagated, allowed_slices)
        print(
            "Gaussian correction restricted to source-labelled Z slices:",
            np.flatnonzero(allowed_slices).tolist(),
        )

    with_source = np.concatenate(
        [labels[source_index:source_index + 1].astype(np.int16), propagated], axis=0
    )
    corrected, probabilities, rows = correct_gaussian_sequence(
        with_source,
        anchor_indices=(0,),
        sigma_candidates=sigma_candidates,
        max_volume_change=max_volume_change,
        min_invalid_dice=min_invalid_dice,
        min_valid_dice=min_valid_dice,
        min_smoothing_improvement=min_smoothing_improvement,
        allowed_slices=allowed_slices,
    )
    annotated_rows = [
        {"original_frame_index": int(selected[int(row["frame_index"])]), **row}
        for row in rows
    ]

    os.makedirs(output_dir, exist_ok=True)
    if allowed_slices is not None:
        np.save(os.path.join(output_dir, "labelled_slice_mask.npy"), allowed_slices)
        np.savetxt(
            os.path.join(output_dir, "labelled_slice_indices.txt"),
            np.flatnonzero(allowed_slices),
            fmt="%d",
        )
    corrected_path = os.path.join(
        output_dir, "gaussian_topology_corrected_labels_sequence.nii.gz"
    )
    corrected_with_source_path = os.path.join(
        output_dir, "gaussian_topology_corrected_labels_with_source.nii.gz"
    )
    save_nii(corrected[1:].astype(np.int16), corrected_path)
    save_nii(corrected.astype(np.int16), corrected_with_source_path)
    save_nii(
        corrected[1:].astype(np.int16),
        os.path.join(output_dir, "final_labels_sequence.nii.gz"),
    )
    probability_path = os.path.join(output_dir, "gaussian_label_probabilities.npz")
    np.savez_compressed(
        probability_path,
        probabilities=probabilities[1:].astype(np.float32),
        labels=np.asarray(LABEL_VALUES, dtype=np.int16),
        selected_frame_indices=selected[1:].astype(np.int32),
    )
    topology_path = save_gaussian_topology_metrics(
        os.path.join(output_dir, "gaussian_splat_topology_metrics.csv"),
        annotated_rows,
    )
    np.savetxt(
        os.path.join(output_dir, "selected_frame_indices.txt"), selected, fmt="%d"
    )

    spacing = metadata.get("voxel_spacing")
    spacing = (
        tuple(float(value) for value in np.asarray(spacing).reshape(-1)[:3])
        if spacing is not None else (1.0, 1.0, 1.0)
    )
    metric_rows = []
    for local_index, original_index in enumerate(selected[1:], start=1):
        original_index = int(original_index)
        if original_index >= labels.shape[0] or not label_available[original_index]:
            continue
        target = labels[original_index]
        prediction = corrected[local_index]
        for label in eval_labels:
            metric_rows.append([
                original_index,
                int(label),
                dice_score(prediction, target, label),
                mean_contour_distance(prediction, target, label),
                mean_contour_distance(prediction, target, label, spacing=spacing),
            ])
    metrics_path = None
    if metric_rows:
        metrics_path = os.path.join(output_dir, "gaussian_label_metrics.csv")
        np.savetxt(
            metrics_path,
            np.asarray(metric_rows, dtype=np.float64),
            delimiter=",",
            header="frame_index,label,dice,mcd_vox,mcd_mm",
            comments="",
        )

    if slice_index is None:
        spatial_axis = {"x": 1, "y": 2, "z": 3}[slice_axis]
        slice_index = int(corrected.shape[spatial_axis] // 2)
    gif_path = None
    if save_gif:
        from VisualizePointCloud4D import save_pointcloud_4d_visualization

        gif_path = os.path.join(output_dir, gif_name)
        save_pointcloud_4d_visualization(
            result_dir=result_dir,
            output=gif_path,
            predicted_source="warped",
            label_source="propagated",
            label_path_override=corrected_path,
            label_name_override="Gaussian + topology corrected",
            slice_axis=slice_axis,
            slice_index=slice_index,
            duration=gif_duration,
        )
    pointcloud_gif_path = None
    pointcloud_count = None
    if save_pointcloud_gif:
        from VisualizePointCloudSequence4D import save_propagated_pointcloud_animation

        pointcloud_gif_path = os.path.join(output_dir, pointcloud_gif_name)
        _, _, pointcloud_count = save_propagated_pointcloud_animation(
            result_dir=result_dir,
            output=pointcloud_gif_path,
            predicted_source="warped",
            label_source="propagated",
            label_path_override=corrected_path,
            label_name_override="Gaussian + topology corrected",
            num_points=pointcloud_num_points,
            sampling=pointcloud_sampling,
            duration=gif_duration,
            point_size=pointcloud_point_size,
            point_alpha=pointcloud_point_alpha,
            elevation=pointcloud_elevation,
            azimuth=pointcloud_azimuth,
        )
    return {
        "patient_id": metadata["patient_id"],
        "selected_indices": selected,
        "corrected_labels": corrected[1:],
        "corrected_path": corrected_path,
        "probability_path": probability_path,
        "topology_path": topology_path,
        "metrics_path": metrics_path,
        "gif_path": gif_path,
        "pointcloud_gif_path": pointcloud_gif_path,
        "pointcloud_count": pointcloud_count,
        "slice_index": slice_index,
        "rows": annotated_rows,
        "metric_rows": metric_rows,
    }


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Apply topology-constrained dense Gaussian label splatting to an "
            "existing one-direction PointODE result."
        )
    )
    parser.add_argument("--sequence_npz", required=True)
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--gaussian_sigmas", type=float, nargs="+", default=[0.6, 0.9, 1.2])
    parser.add_argument("--gaussian_max_volume_change", type=float, default=0.25)
    parser.add_argument("--gaussian_min_invalid_dice", type=float, default=0.70)
    parser.add_argument("--gaussian_min_valid_dice", type=float, default=0.90)
    parser.add_argument("--gaussian_min_smoothing_improvement", type=float, default=0.02)
    parser.add_argument("--eval_labels", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument(
        "--labelled_slices_only",
        "--labeled_slices_only",
        action="store_true",
        dest="labelled_slices_only",
        help=(
            "Run label splatting only on Z slices that contain a foreground "
            "label in the source ED/ES anchor."
        ),
    )
    parser.add_argument(
        "--all_label_slices",
        action="store_false",
        dest="labelled_slices_only",
        help="Run Gaussian correction on every Z slice.",
    )
    parser.set_defaults(labelled_slices_only=True)
    parser.add_argument("--no_gif", action="store_true")
    parser.add_argument("--gif_name", default="ed_to_es_gaussian_label_propagation.gif")
    parser.add_argument("--slice_axis", choices=["x", "y", "z"], default="z")
    parser.add_argument("--slice_index", type=int, default=None)
    parser.add_argument("--gif_duration", type=float, default=0.35)
    parser.add_argument("--no_pointcloud_gif", action="store_true")
    parser.add_argument(
        "--pointcloud_gif_name", default="ed_to_es_gaussian_pointcloud_4d.gif"
    )
    parser.add_argument(
        "--pointcloud_sampling", choices=["gradient", "uniform", "dense"], default="dense"
    )
    parser.add_argument("--pointcloud_num_points", type=int, default=0)
    parser.add_argument("--pointcloud_point_size", type=float, default=0.45)
    parser.add_argument("--pointcloud_point_alpha", type=float, default=0.60)
    parser.add_argument("--pointcloud_elevation", type=float, default=24.0)
    parser.add_argument("--pointcloud_azimuth", type=float, default=-58.0)
    return parser


def main(config):
    result = apply_gaussian_to_direction_result(
        sequence_npz=config.sequence_npz,
        result_dir=config.result_dir,
        output_dir=config.output_dir,
        sigma_candidates=config.gaussian_sigmas,
        max_volume_change=config.gaussian_max_volume_change,
        min_invalid_dice=config.gaussian_min_invalid_dice,
        min_valid_dice=config.gaussian_min_valid_dice,
        min_smoothing_improvement=config.gaussian_min_smoothing_improvement,
        eval_labels=config.eval_labels,
        save_gif=not config.no_gif,
        gif_name=config.gif_name,
        slice_axis=config.slice_axis,
        slice_index=config.slice_index,
        gif_duration=config.gif_duration,
        save_pointcloud_gif=not config.no_pointcloud_gif,
        pointcloud_gif_name=config.pointcloud_gif_name,
        pointcloud_sampling=config.pointcloud_sampling,
        pointcloud_num_points=config.pointcloud_num_points,
        pointcloud_point_size=config.pointcloud_point_size,
        pointcloud_point_alpha=config.pointcloud_point_alpha,
        pointcloud_elevation=config.pointcloud_elevation,
        pointcloud_azimuth=config.pointcloud_azimuth,
        labelled_slices_only=config.labelled_slices_only,
    )
    non_anchor_rows = [row for row in result["rows"] if not row["is_anchor"]]
    improved = sum(
        row["topology_score_after"] < row["topology_score_before"]
        for row in non_anchor_rows
    )
    changed = sum(row["changed_voxels"] > 0 for row in non_anchor_rows)
    unresolved = sum(row["topology_score_after"] > 0 for row in non_anchor_rows)
    print("---One-direction Gaussian topology correction for %s---" % result["patient_id"])
    print("Selected original frames:", result["selected_indices"].tolist())
    print(
        "Changed slices: %d | topology improved: %d | unresolved: %d"
        % (changed, improved, unresolved)
    )
    if result["metric_rows"]:
        metrics = np.asarray(result["metric_rows"], dtype=np.float64)
        print(
            "Available target metrics | mean Dice %.4f | mean MCD %.4f mm"
            % (np.nanmean(metrics[:, 2]), np.nanmean(metrics[:, 4]))
        )
    print("Final labels:", result["corrected_path"])
    print("Topology metrics:", result["topology_path"])
    if result["metrics_path"] is not None:
        print("Label metrics:", result["metrics_path"])
    if result["gif_path"] is not None:
        print("Middle-slice GIF (z=%d): %s" % (result["slice_index"], result["gif_path"]))
    if result["pointcloud_gif_path"] is not None:
        print(
            "Full-volume point-cloud 4D GIF (%d points/frame): %s"
            % (result["pointcloud_count"], result["pointcloud_gif_path"])
        )


if __name__ == "__main__":
    main(build_argument_parser().parse_args())
