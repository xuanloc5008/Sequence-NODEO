import os
import sys
import glob
import numpy as np
import nibabel as nib

sys.path.append("/Users/xuanloc/Documents/NODE/NODEO-DIR")
from EvaluateACDCPaperProtocol import LABEL_NAMES, representative_lv_slices
from SequentialRegistration import dice_score, mean_contour_distance
from SectorCorrectNODEOLabels import correct_label_sequence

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

def mean_contour_distance_2d(pred, target, label, spacing):
    try:
        return mean_contour_distance(pred, target, label, spacing)
    except:
        return np.nan

def evaluate_patient(patient_dir, slice_names, slice_fractions, eval_labels):
    patient_id = os.path.basename(patient_dir)
    seq_path = os.path.join(patient_dir, "preprocessed", f"{patient_id}_sequence.npz")
    if not os.path.exists(seq_path):
        return []
    
    data = np.load(seq_path, allow_pickle=False)
    ed_idx = int(data["ed_frame_index0"]) if "ed_frame_index0" in data else -1
    es_idx = int(data["es_frame_index0"]) if "es_frame_index0" in data else -1
    labels = data["labels"].astype(np.int16)
    label_available = data["label_available"].astype(bool)
    
    # We evaluate on es_to_ed sequence
    es_to_ed_dir = os.path.join(patient_dir, "results", "es_to_ed", patient_id)
    pred_path = os.path.join(es_to_ed_dir, "warped_labels_sequence.nii.gz")
    if not os.path.exists(pred_path):
        return []
        
    pred_labels = nib.load(pred_path).get_fdata().astype(np.int16)
    
    # Apply post-processing
    corrected_labels, _, _ = correct_label_sequence(
        pred_labels,
    )
    
    indices_path = os.path.join(es_to_ed_dir, "selected_frame_indices.txt")
    df = None
    local_ed_idx = -1
    if os.path.exists(indices_path):
        indices = np.loadtxt(indices_path, dtype=int)
        ed_positions = np.where(indices[1:] == ed_idx)[0]
        if len(ed_positions) > 0:
            local_ed_idx = ed_positions[0]
            df_path = os.path.join(es_to_ed_dir, f"df_{local_ed_idx+1:03d}.nii.gz")
            if os.path.exists(df_path):
                df = nib.load(df_path).get_fdata().astype(np.float32)
                
    if local_ed_idx == -1:
        return []
                
    slice_indices = representative_lv_slices(labels, label_available, slice_fractions, 3)
    
    spacing = data["voxel_spacing"].astype(np.float32) if "voxel_spacing" in data else np.ones(3, dtype=np.float32)
    in_plane_spacing = tuple(float(v) for v in spacing[:2])
    
    target_label = labels[ed_idx]
    pred_label = corrected_labels[local_ed_idx]
    
    rows = []
    for slice_name, slice_index in zip(slice_names, slice_indices):
        pred_slice = pred_label[:, :, slice_index]
        target_slice = target_label[:, :, slice_index]
        jvol = jacobian_volume_error_2d(df, slice_index)
        
        for label in eval_labels:
            rows.append({
                "method": "Ours-PostProcessed",
                "patient_id": patient_id,
                "slice_name": slice_name,
                "slice_index": slice_index,
                "label": int(label),
                "label_name": LABEL_NAMES.get(int(label), str(label)),
                "dice": dice_score(pred_slice, target_slice, int(label)),
                "mcd_mm": mean_contour_distance_2d(pred_slice, target_slice, int(label), in_plane_spacing),
                "jacobian_volume_error": jvol,
            })
    return rows

def main():
    test_set_dir = "/Users/xuanloc/Documents/NODE/NODEO-DIR/nodeo-test-set"
    patient_dirs = glob.glob(os.path.join(test_set_dir, "patient*"))
    slice_names_for_eval = ["basal", "mid", "apical"]
    slice_fractions = [0.25, 0.50, 0.75]
    eval_labels = [1, 2, 3] # RV, MYO, LV
    
    all_rows = []
    for pdir in sorted(patient_dirs):
        rows = evaluate_patient(pdir, slice_names_for_eval, slice_fractions, eval_labels)
        all_rows.extend(rows)
        
    # Group by slice_name
    groups = {}
    for row in all_rows:
        key = row["slice_name"]
        groups.setdefault(key, []).append(row)
        
    print(f"{'Slice':<10} | {'MCD (mean±std)':<18} | {'Dice (mean±std)':<18} | {'||J||-1 (mean±std)':<18}")
    print("-" * 75)
    for slice_name in ["apical", "mid", "basal"]:
        group = groups.get(slice_name, [])
        if not group:
            continue
        mcd = [float(r["mcd_mm"]) for r in group if not np.isnan(r["mcd_mm"])]
        dice = [float(r["dice"]) for r in group if not np.isnan(r["dice"])]
        jvol = [float(r["jacobian_volume_error"]) for r in group if not np.isnan(r["jacobian_volume_error"])]
        
        mcd_str = f"{np.nanmean(mcd):.3f}({np.nanstd(mcd):.3f})" if len(mcd) else "N/A"
        dice_str = f"{np.nanmean(dice):.3f}({np.nanstd(dice):.3f})" if len(dice) else "N/A"
        jvol_str = f"{np.nanmean(jvol):.3f}({np.nanstd(jvol):.3f})" if len(jvol) else "N/A"
        
        print(f"{slice_name:<10} | {mcd_str:<18} | {dice_str:<18} | {jvol_str:<18}")

if __name__ == "__main__":
    main()
