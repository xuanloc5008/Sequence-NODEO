"""Evaluate label post-processing ablations with one shared protocol."""

import argparse
import csv
import os

import nibabel as nib
import numpy as np

from GaussianSplattingCorrection import topology_error_score
from SectorCorrectNODEOLabels import rv_myo_contact_pixels, topology_metrics
from SequentialRegistration import (
    dice_score,
    load_preprocessed_sequence,
    mean_contour_distance,
)


LABEL_NAMES = {1: "RV", 2: "MYO", 3: "LV"}


def safe_mean(values):
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    return float(np.mean(finite)) if finite.size else float("nan")


def parse_scenario(value):
    if "=" not in value:
        raise argparse.ArgumentTypeError("Scenario must have the form NAME=/path/labels.nii.gz")
    name, path = value.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError("Scenario name and path must be non-empty")
    return name, path


def write_csv(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(config):
    _, metadata = load_preprocessed_sequence(config.sequence_npz)
    labels = metadata.get("labels")
    available = metadata.get("label_available")
    if labels is None or available is None:
        raise ValueError("The sequence NPZ must contain ED/ES labels.")
    selected = np.loadtxt(
        os.path.join(config.raw_result_dir, "selected_frame_indices.txt"),
        dtype=np.int32,
    ).reshape(-1)
    raw_path = os.path.join(config.raw_result_dir, "warped_labels_sequence.nii.gz")
    raw = nib.load(raw_path).get_fdata().astype(np.int16)
    if selected.size != raw.shape[0] + 1:
        raise ValueError("selected_frame_indices.txt does not match the raw label sequence.")

    spacing = tuple(float(value) for value in np.asarray(
        metadata.get("voxel_spacing", (1.0, 1.0, 1.0))
    ).reshape(-1)[:3])
    mask_path = config.slice_mask
    if mask_path is None:
        candidate = os.path.join(config.raw_result_dir, "labelled_slice_mask.npy")
        mask_path = candidate if os.path.exists(candidate) else None
    allowed_slices = (
        np.asarray(np.load(mask_path), dtype=bool).reshape(-1)
        if mask_path is not None else np.any(labels[int(selected[0])] > 0, axis=(0, 1))
    )

    per_label_rows = []
    summary_rows = []
    for scenario_name, label_path in config.scenarios:
        prediction = nib.load(label_path).get_fdata().astype(np.int16)
        if prediction.shape != raw.shape:
            raise ValueError(
                "%s has shape %s, expected %s." % (
                    label_path, prediction.shape, raw.shape
                )
            )

        scenario_metric_rows = []
        for local_index, original_index in enumerate(selected[1:]):
            if original_index >= labels.shape[0] or not available[original_index]:
                continue
            target = labels[int(original_index)]
            for label_value in config.eval_labels:
                row = {
                    "scenario": scenario_name,
                    "local_frame_index": int(local_index + 1),
                    "original_frame_index": int(original_index),
                    "label": int(label_value),
                    "label_name": LABEL_NAMES.get(int(label_value), str(label_value)),
                    "dice": dice_score(prediction[local_index], target, int(label_value)),
                    "mcd_mm": mean_contour_distance(
                        prediction[local_index], target, int(label_value), spacing=spacing
                    ),
                }
                per_label_rows.append(row)
                scenario_metric_rows.append(row)

        topology_error_slices = 0
        detached_slices = 0
        evaluated_slices = 0
        contact_values = []
        for frame in prediction:
            for slice_index in np.flatnonzero(allowed_slices):
                label_slice = frame[:, :, int(slice_index)]
                if not np.any(label_slice > 0):
                    continue
                evaluated_slices += 1
                topology_error_slices += int(
                    topology_error_score(topology_metrics(label_slice)) > 0
                )
                rv = label_slice == 1
                myo = label_slice == 2
                if np.any(rv) and np.any(myo):
                    contact = rv_myo_contact_pixels(rv, myo)
                    contact_values.append(contact)
                    detached_slices += int(contact < config.min_rv_myo_contact_pixels)

        class_dice = {}
        for label_value in config.eval_labels:
            class_dice[int(label_value)] = safe_mean([
                row["dice"] for row in scenario_metric_rows
                if row["label"] == int(label_value)
            ])
        summary_rows.append({
            "scenario": scenario_name,
            "label_path": os.path.abspath(label_path),
            "evaluated_target_frames": len(set(
                row["original_frame_index"] for row in scenario_metric_rows
            )),
            "mean_dice": safe_mean([row["dice"] for row in scenario_metric_rows]),
            "rv_dice": class_dice.get(1, float("nan")),
            "myo_dice": class_dice.get(2, float("nan")),
            "lv_dice": class_dice.get(3, float("nan")),
            "mean_mcd_mm": safe_mean([row["mcd_mm"] for row in scenario_metric_rows]),
            "evaluated_topology_slices": evaluated_slices,
            "topology_error_slices": topology_error_slices,
            "rv_myo_insufficient_contact_slices": detached_slices,
            "mean_rv_myo_contact_pixels": safe_mean(contact_values),
            "changed_voxels_from_raw": int(np.sum(prediction != raw)),
            "changed_fraction_from_raw": float(np.mean(prediction != raw)),
        })

    per_label_path = os.path.join(config.output_dir, "ablation_per_label_metrics.csv")
    summary_path = os.path.join(config.output_dir, "ablation_summary.csv")
    write_csv(
        per_label_path,
        per_label_rows,
        [
            "scenario", "local_frame_index", "original_frame_index",
            "label", "label_name", "dice", "mcd_mm",
        ],
    )
    write_csv(
        summary_path,
        summary_rows,
        [
            "scenario", "label_path", "evaluated_target_frames", "mean_dice",
            "rv_dice", "myo_dice", "lv_dice", "mean_mcd_mm",
            "evaluated_topology_slices", "topology_error_slices",
            "rv_myo_insufficient_contact_slices", "mean_rv_myo_contact_pixels",
            "changed_voxels_from_raw", "changed_fraction_from_raw",
        ],
    )
    print("Ablation summary:", summary_path)
    for row in summary_rows:
        print(
            "%-38s Dice=%7.4f MCD=%7.3fmm topology_errors=%d RV-MYO=%d"
            % (
                row["scenario"], row["mean_dice"], row["mean_mcd_mm"],
                row["topology_error_slices"],
                row["rv_myo_insufficient_contact_slices"],
            )
        )
    return summary_path, per_label_path


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence_npz", required=True)
    parser.add_argument("--raw_result_dir", required=True)
    parser.add_argument("--scenario", dest="scenarios", action="append", type=parse_scenario, required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--slice_mask", default=None)
    parser.add_argument("--eval_labels", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--min_rv_myo_contact_pixels", type=int, default=12)
    return parser


if __name__ == "__main__":
    evaluate(build_parser().parse_args())
