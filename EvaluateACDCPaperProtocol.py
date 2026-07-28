import argparse
import csv
import glob
import math
import os

import nibabel as nib
import numpy as np
from scipy import ndimage

from SequentialRegistration import dice_score, warp_label_sequence


LABEL_NAMES = {
    1: "RV",
    2: "MYO",
    3: "LV",
}


PAPER_SOTA_TABLE3 = [
    ("FFD-VP", "apical", 2.784, 1.648, 0.684, 0.143, 0.148, 0.075),
    ("FFD-VP", "mid", 2.442, 1.352, 0.756, 0.088, 0.147, 0.072),
    ("FFD-VP", "basal", 2.925, 1.328, 0.731, 0.120, 0.135, 0.052),
    ("dDemons", "apical", 2.437, 1.453, 0.707, 0.128, 0.132, 0.043),
    ("dDemons", "mid", 1.993, 1.112, 0.788, 0.075, 0.141, 0.048),
    ("dDemons", "basal", 2.295, 1.174, 0.778, 0.102, 0.132, 0.031),
    ("Motion-Net", "apical", 2.853, 1.301, 0.656, 0.142, 0.171, 0.060),
    ("Motion-Net", "mid", 2.799, 1.007, 0.745, 0.105, 0.167, 0.056),
    ("Motion-Net", "basal", 2.814, 1.236, 0.751, 0.123, 0.167, 0.049),
    ("BINN", "apical", 2.450, 1.253, 0.707, 0.147, 0.158, 0.081),
    ("BINN", "mid", 2.210, 0.918, 0.783, 0.097, 0.148, 0.056),
    ("BINN", "basal", 2.229, 0.860, 0.789, 0.091, 0.161, 0.063),
    ("Generative-BINN", "apical", 2.101, 1.312, 0.731, 0.137, 0.134, 0.091),
    ("Generative-BINN", "mid", 1.646, 0.971, 0.818, 0.055, 0.134, 0.067),
    ("Generative-BINN", "basal", 1.660, 0.671, 0.829, 0.067, 0.138, 0.060),
]


def iter_sequence_paths(patterns):
    paths = []
    for pattern in patterns:
        paths.extend(glob.glob(pattern))
    return sorted(set(paths))


def patient_id_from_sequence_path(path):
    name = os.path.basename(path)
    if name.endswith("_sequence.npz"):
        return name[:-len("_sequence.npz")]
    return os.path.splitext(name)[0]


def load_frame_indices(result_dir):
    path = os.path.join(result_dir, "selected_frame_indices.txt")
    if not os.path.exists(path):
        return None
    return np.loadtxt(path, dtype=np.int32).reshape(-1)


def load_displacement_fields(result_dir):
    paths = sorted(glob.glob(os.path.join(result_dir, "df_t*.nii.gz")))
    fields = []
    for path in paths:
        data = nib.load(path).get_fdata().astype(np.float32)
        if data.ndim == 5 and data.shape[-2] == 1 and data.shape[-1] == 3:
            data = data[:, :, :, 0, :]
        if data.ndim != 4 or data.shape[-1] != 3:
            raise ValueError("Expected displacement field [X,Y,Z,3], got %s from %s" % (data.shape, path))
        fields.append(data)
    return fields


def load_or_build_warped_labels(sequence_npz, result_dir, labels, selected_indices, device):
    path = os.path.join(result_dir, "warped_labels_sequence.nii.gz")
    if os.path.exists(path):
        data = nib.load(path).get_fdata().astype(np.int16)
        if data.shape[0] == selected_indices.size - 1:
            return data

    dfs = load_displacement_fields(result_dir)
    if len(dfs) != selected_indices.size - 1:
        raise ValueError("Expected %d df_t*.nii.gz files in %s, found %d" % (
            selected_indices.size - 1, result_dir, len(dfs)))

    import torch

    source_idx = int(selected_indices[0])
    dfs_t = torch.from_numpy(np.stack(dfs, axis=0)).permute(0, 4, 1, 2, 3)
    return warp_label_sequence(torch.device(device), labels[source_idx], dfs_t)


def surface_mask_2d(mask):
    if not np.any(mask):
        return mask
    eroded = ndimage.binary_erosion(mask, structure=np.ones((3, 3)), border_value=0)
    return np.logical_and(mask, np.logical_not(eroded))


def mean_contour_distance_2d(pred, target, label, spacing):
    pred_surface = surface_mask_2d(pred == label)
    target_surface = surface_mask_2d(target == label)
    if not np.any(pred_surface) or not np.any(target_surface):
        return float("nan")
    dist_to_target = ndimage.distance_transform_edt(np.logical_not(target_surface), sampling=spacing)
    dist_to_pred = ndimage.distance_transform_edt(np.logical_not(pred_surface), sampling=spacing)
    return float(0.5 * (dist_to_target[pred_surface].mean() + dist_to_pred[target_surface].mean()))


def representative_lv_slices(labels, label_available, fractions, lv_label):
    available = np.where(label_available)[0]
    if available.size == 0:
        raise ValueError("No ACDC labels are available in this sequence.")
    lv_mask = np.any(labels[available] == lv_label, axis=0)
    z_nonzero = np.where(np.any(lv_mask, axis=(0, 1)))[0]
    if z_nonzero.size == 0:
        raise ValueError("No LV voxels found for label %d." % lv_label)
    z0 = int(z_nonzero.min())
    z1 = int(z_nonzero.max())
    return [int(round(z0 + float(frac) * (z1 - z0))) for frac in fractions]


def jacobian_volume_error_2d(df, slice_index):
    if df is None:
        return float("nan")
    if slice_index < 0 or slice_index >= df.shape[2]:
        return float("nan")
    plane = df[:, :, slice_index, :2]
    x_grid, y_grid = np.meshgrid(
        np.arange(plane.shape[0], dtype=np.float32),
        np.arange(plane.shape[1], dtype=np.float32),
        indexing="ij",
    )
    phi_x = x_grid + plane[:, :, 0]
    phi_y = y_grid + plane[:, :, 1]
    dphi_x_dx, dphi_x_dy = np.gradient(phi_x)
    dphi_y_dx, dphi_y_dy = np.gradient(phi_y)
    jdet = dphi_x_dx * dphi_y_dy - dphi_x_dy * dphi_y_dx
    return float(np.mean(np.abs(np.abs(jdet) - 1.0)))


def safe_mean(values):
    finite = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not finite:
        return float("nan")
    return sum(finite) / len(finite)


def safe_std(values):
    finite = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not finite:
        return float("nan")
    mean = safe_mean(finite)
    return math.sqrt(sum((v - mean) ** 2 for v in finite) / len(finite))


def evaluate_method_for_patient(method_name, method_root, sequence_path, data, slice_names, slice_indices,
                                eval_labels, device):
    patient_id = patient_id_from_sequence_path(sequence_path)
    result_dir = os.path.join(method_root, patient_id)
    if not os.path.isdir(result_dir) and os.path.exists(os.path.join(method_root, "selected_frame_indices.txt")):
        result_dir = method_root
    if not os.path.isdir(result_dir):
        return []

    selected_indices = load_frame_indices(result_dir)
    if selected_indices is None:
        raise FileNotFoundError("Missing selected_frame_indices.txt in %s" % result_dir)

    ed_idx = int(data["ed_frame_index0"]) if "ed_frame_index0" in data else -1
    es_idx = int(data["es_frame_index0"]) if "es_frame_index0" in data else -1
    labels = data["labels"].astype(np.int16)
    label_available = data["label_available"].astype(bool)
    if ed_idx < 0 or es_idx < 0:
        raise ValueError("Missing ED/ES metadata for %s" % sequence_path)
    if selected_indices[0] != es_idx:
        raise ValueError("%s/%s is not ES-to-ED: selected source=%d, ES=%d" % (
            method_name, patient_id, int(selected_indices[0]), es_idx))
    ed_positions = np.where(selected_indices[1:] == ed_idx)[0]
    if ed_positions.size == 0:
        raise ValueError("%s/%s does not include ED target %d in selected indices %s" % (
            method_name, patient_id, ed_idx, selected_indices.tolist()))
    local_target_idx = int(ed_positions[0])

    warped_labels = load_or_build_warped_labels(sequence_path, result_dir, labels, selected_indices, device)
    pred_label = warped_labels[local_target_idx]
    target_label = labels[ed_idx]

    dfs = load_displacement_fields(result_dir)
    df = dfs[local_target_idx] if local_target_idx < len(dfs) else None

    spacing = data["voxel_spacing"].astype(np.float32) if "voxel_spacing" in data else np.ones(3, dtype=np.float32)
    in_plane_spacing = tuple(float(v) for v in spacing[:2])
    rows = []
    for slice_name, slice_index in zip(slice_names, slice_indices):
        pred_slice = pred_label[:, :, slice_index]
        target_slice = target_label[:, :, slice_index]
        jvol = jacobian_volume_error_2d(df, slice_index)
        for label in eval_labels:
            rows.append({
                "method": method_name,
                "patient_id": patient_id,
                "slice_name": slice_name,
                "slice_index": slice_index,
                "label": int(label),
                "label_name": LABEL_NAMES.get(int(label), str(label)),
                "dice": dice_score(pred_slice, target_slice, int(label)),
                "mcd_mm": mean_contour_distance_2d(pred_slice, target_slice, int(label), in_plane_spacing),
                "jacobian_volume_error": jvol,
                "source_frame": es_idx,
                "target_frame": ed_idx,
                "result_dir": result_dir,
            })
    return rows


def summarize(rows, keys, output_path):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        groups.setdefault(key, []).append(row)

    out_rows = []
    for key, group_rows in sorted(groups.items()):
        row = {name: value for name, value in zip(keys, key)}
        for metric in ("dice", "mcd_mm", "jacobian_volume_error"):
            values = [float(g[metric]) for g in group_rows]
            row[metric + "_mean"] = safe_mean(values)
            row[metric + "_std"] = safe_std(values)
        row["n"] = len(group_rows)
        out_rows.append(row)

    write_csv(output_path, out_rows)
    return out_rows


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_sota_reference(output_dir):
    rows = []
    for method, slice_name, mcd_mean, mcd_std, dice_mean, dice_std, j_mean, j_std in PAPER_SOTA_TABLE3:
        rows.append({
            "method": method,
            "slice_name": slice_name,
            "mcd_mm_mean": mcd_mean,
            "mcd_mm_std": mcd_std,
            "dice_mean": dice_mean,
            "dice_std": dice_std,
            "jacobian_volume_error_mean": j_mean,
            "jacobian_volume_error_std": j_std,
        })
    write_csv(os.path.join(output_dir, "paper_table3_sota_reference.csv"), rows)


def parse_method_roots(values):
    roots = []
    for value in values:
        if "=" not in value:
            raise ValueError("Method roots must use NAME=DIR, got %s" % value)
        name, root = value.split("=", 1)
        roots.append((name, root))
    return roots


def main(config):
    if len(config.slice_names) != len(config.slice_fractions):
        raise ValueError("--slice_names and --slice_fractions must have the same length")
    if not config.method_root:
        raise ValueError("Pass at least one --method_root NAME=DIR, e.g. --method_root Ours-Pair=./result_pair")

    sequence_paths = iter_sequence_paths(config.sequence_patterns)
    if config.patient_ids:
        wanted = set(config.patient_ids)
        sequence_paths = [p for p in sequence_paths if patient_id_from_sequence_path(p) in wanted]
    if config.max_patients is not None:
        sequence_paths = sequence_paths[:config.max_patients]
    if not sequence_paths:
        raise FileNotFoundError("No sequence files matched %s" % config.sequence_patterns)

    method_roots = parse_method_roots(config.method_root)
    rows = []
    for sequence_path in sequence_paths:
        data = np.load(sequence_path, allow_pickle=False)
        labels = data["labels"].astype(np.int16)
        label_available = data["label_available"].astype(bool)
        slice_indices = representative_lv_slices(
            labels,
            label_available,
            config.slice_fractions,
            config.lv_label,
        )
        for method_name, method_root in method_roots:
            rows.extend(evaluate_method_for_patient(
                method_name=method_name,
                method_root=method_root,
                sequence_path=sequence_path,
                data=data,
                slice_names=config.slice_names,
                slice_indices=slice_indices,
                eval_labels=config.eval_labels,
                device=config.device,
            ))

    if not rows:
        raise FileNotFoundError("No matching patient result folders were found for the provided method roots.")

    os.makedirs(config.output_dir, exist_ok=True)
    write_csv(os.path.join(config.output_dir, "acdc_paper_metrics.csv"), rows)
    summarize(rows, ["method", "slice_name", "label", "label_name"],
              os.path.join(config.output_dir, "acdc_paper_summary_by_label.csv"))
    summarize(rows, ["method", "slice_name"],
              os.path.join(config.output_dir, "acdc_paper_summary.csv"))
    if config.write_sota_reference:
        write_sota_reference(config.output_dir)

    print("Saved metrics:", os.path.join(config.output_dir, "acdc_paper_metrics.csv"))
    print("Saved summary:", os.path.join(config.output_dir, "acdc_paper_summary.csv"))
    print("Saved label summary:", os.path.join(config.output_dir, "acdc_paper_summary_by_label.csv"))
    if config.write_sota_reference:
        print("Saved paper SOTA reference:", os.path.join(config.output_dir, "paper_table3_sota_reference.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_patterns", type=str, nargs="+", default=["./preprocessed_sequences/*_sequence.npz"])
    parser.add_argument("--method_root", type=str, nargs="+", required=True,
                        help="One or more NAME=DIR roots, e.g. Ours-Pair=./result_acdc_pair Ours-Sequence=./result_acdc_sequence.")
    parser.add_argument("--output_dir", type=str, default="./result_acdc_paper_eval")
    parser.add_argument("--patient_ids", type=str, nargs="+", default=None)
    parser.add_argument("--max_patients", type=int, default=None)
    parser.add_argument("--slice_names", type=str, nargs="+", default=["basal", "mid", "apical"])
    parser.add_argument("--slice_fractions", type=float, nargs="+", default=[0.25, 0.50, 0.75])
    parser.add_argument("--eval_labels", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--lv_label", type=int, default=3)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--write_sota_reference", action="store_true", default=True)
    parser.add_argument("--no_sota_reference", action="store_false", dest="write_sota_reference")
    main(parser.parse_args())
