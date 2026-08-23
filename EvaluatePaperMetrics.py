import os
import glob
import nibabel as nib
import numpy as np
import monai.metrics
import torch
from SectorCorrectNODEOLabels import correct_label_sequence, topology_metrics, rv_topology_ok, rv_myo_contact_pixels, RV_LABEL, MYO_LABEL, topology_ok

def calculate_topology_errors(metrics, slice_lbl):
    # myo topology error
    myo_err = int(not topology_ok(metrics))
    
    # RV detached if there is RV and MYO, but contact pixels < 8
    has_rv = np.any(slice_lbl == RV_LABEL)
    has_myo = np.any(slice_lbl == MYO_LABEL)
    if has_rv and has_myo:
        contact = rv_myo_contact_pixels(slice_lbl == RV_LABEL, slice_lbl == MYO_LABEL)
        rv_detach = int(contact < 8)
    else:
        rv_detach = 0
        
    rv_topo_err = int(not rv_topology_ok(metrics))
    
    # Total topological errors (as evaluated in the paper ablation)
    total_err = myo_err + rv_detach + rv_topo_err
    return total_err, rv_detach, myo_err, rv_topo_err

def evaluate_patient(patient_dir):
    pid = os.path.basename(patient_dir)
    npz_path = os.path.join(patient_dir, "preprocessed", f"{pid}_sequence.npz")
    merged_dir = os.path.join(patient_dir, "results", "bidirectional_merged", pid)
    warped_path = os.path.join(merged_dir, "gaussian_topology_corrected_labels_sequence.nii.gz")
    final_path = os.path.join(merged_dir, "final_labels_sequence.nii.gz")
    
    if not os.path.exists(npz_path) or not os.path.exists(warped_path):
        return None
        
    data = np.load(npz_path)
    if "labels" not in data or "label_available" not in data:
        return None
        
    gt_labels = data["labels"]
    label_available = data["label_available"]
    spacing = tuple(data["voxel_spacing"][:2])
    
    warped_img = nib.load(warped_path)
    warped_labels = warped_img.get_fdata().astype(np.int16)
    
    # Run Ablations
    print(f"Running ablations for {pid}...")
    # Config 1: Sector-based MYO/LV only
    config1 = correct_label_sequence(
        warped_labels, pixel_spacing=spacing,
        enforce_rv_myo_attachment=False, enforce_edt_hole_filling=False
    )[0]
    # Config 2: + RV Attachment
    config2 = correct_label_sequence(
        warped_labels, pixel_spacing=spacing,
        enforce_rv_myo_attachment=True, enforce_edt_hole_filling=False
    )[0]
    # Config 3: Full (Proposed Pipeline)
    config3 = nib.load(final_path).get_fdata().astype(np.int16)
    
    # Topology Errors [Raw, Config1, Config2, Config3]
    configs = [warped_labels, config1, config2, config3]
    topo_stats = {i: {"total": 0, "rv_detach": 0, "b0": 0, "b1": 0} for i in range(4)}
    
    for c_idx, config_labels in enumerate(configs):
        # config_labels shape [T, X, Y, Z]
        for t in range(config_labels.shape[0]):
            for z in range(config_labels.shape[3]):
                slice_lbl = config_labels[t, :, :, z]
                if np.any(slice_lbl > 0):
                    m = topology_metrics(slice_lbl)
                    err, rvd, myoe, rve = calculate_topology_errors(m, slice_lbl)
                    topo_stats[c_idx]["total"] += err
                    topo_stats[c_idx]["rv_detach"] += rvd
                    topo_stats[c_idx]["b0"] += myoe
                    topo_stats[c_idx]["b1"] += rve
                    
    # Geometric Fidelity (on frames where GT is available)
    # Exclude ED (frame 0) since it's the source.
    eval_frames = [f for f in np.where(label_available)[0] if f != 0]
    
    geo_stats = {"raw": {"dsc": [], "hd95": []}, "proposed": {"dsc": [], "hd95": []}}
    
    if len(eval_frames) > 0:
        def compute_metrics_for_frame(pred_vol, gt_vol):
            dsc_list = []
            hd_list = []
            for class_idx in [3, 1, 2]: # LV, RV, MYO
                p = torch.tensor(pred_vol == class_idx).unsqueeze(0).unsqueeze(0)
                g = torch.tensor(gt_vol == class_idx).unsqueeze(0).unsqueeze(0)
                if g.sum() == 0:
                    continue
                dsc = monai.metrics.compute_dice(p, g).item()
                # compute_hausdorff_distance expects spacing in shape, but defaults to pixels if none. We can pass spacing if needed.
                hd = monai.metrics.compute_hausdorff_distance(p, g, percentile=95).item()
                dsc_list.append(dsc)
                hd_list.append(hd)
            return dsc_list, hd_list
            
        for f in eval_frames:
            gt_f = gt_labels[f]
            r_dsc, r_hd = compute_metrics_for_frame(warped_labels[f], gt_f)
            p_dsc, p_hd = compute_metrics_for_frame(config3[f], gt_f)
            
            geo_stats["raw"]["dsc"].append(r_dsc)
            geo_stats["raw"]["hd95"].append(r_hd)
            geo_stats["proposed"]["dsc"].append(p_dsc)
            geo_stats["proposed"]["hd95"].append(p_hd)

    return topo_stats, geo_stats

if __name__ == "__main__":
    test_set_dir = "/Users/xuanloc/Documents/NODE/NODEO-DIR/nodeo-test-set"
    patient_dirs = sorted(glob.glob(os.path.join(test_set_dir, "patient*")))
    
    final_topo = {i: {"total": 0, "rv_detach": 0, "b0": 0, "b1": 0} for i in range(4)}
    all_geo_raw_dsc = []
    all_geo_raw_hd = []
    all_geo_prop_dsc = []
    all_geo_prop_hd = []
    
    for pdir in patient_dirs:
        res = evaluate_patient(pdir)
        if res:
            topo, geo = res
            for i in range(4):
                for k in final_topo[i]:
                    final_topo[i][k] += topo[i][k]
            if len(geo["raw"]["dsc"]) > 0:
                all_geo_raw_dsc.extend(geo["raw"]["dsc"])
                all_geo_raw_hd.extend(geo["raw"]["hd95"])
                all_geo_prop_dsc.extend(geo["proposed"]["dsc"])
                all_geo_prop_hd.extend(geo["proposed"]["hd95"])
                
    print("\n" + "="*80)
    print("TABLE I: COMPARISON OF TOPOLOGICAL ERRORS BEFORE AND AFTER POST-PROCESSING")
    print(f"Metric\t\t\t\tRaw Warped Labels\tProposed Pipeline")
    print(f"Total Topology Errors\t\t{final_topo[0]['total']}\t\t\t{final_topo[3]['total']}")
    print(f"RV Detachment Errors\t\t{final_topo[0]['rv_detach']}\t\t\t{final_topo[3]['rv_detach']}")
    print(f"Slices with MYO topology err\t{final_topo[0]['b0']}\t\t\t{final_topo[3]['b0']}")
    print(f"Slices with RV topology err\t{final_topo[0]['b1']}\t\t\t{final_topo[3]['b1']}")
    
    print("\n" + "="*80)
    print("TABLE II: GEOMETRIC FIDELITY: DICE (DSC) AND HAUSDORFF (HD95)")
    raw_dsc = np.nanmean(all_geo_raw_dsc, axis=0)
    raw_hd = np.nanmean(all_geo_raw_hd, axis=0)
    prop_dsc = np.nanmean(all_geo_prop_dsc, axis=0)
    prop_hd = np.nanmean(all_geo_prop_hd, axis=0)
    print(f"Structure\tRaw Warped (DSC, HD95)\tProposed Pipeline (DSC, HD95)")
    structs = ["LV Cavity", "RV Cavity", "LV Myocardium"]
    for idx, name in enumerate(structs):
        if len(raw_dsc) > 0:
            print(f"{name}\t{raw_dsc[idx]:.4f} \t {raw_hd[idx]:.4f}\t\t{prop_dsc[idx]:.4f} \t {prop_hd[idx]:.4f}")
        
    print("\n" + "="*80)
    print("TABLE III: ABLATION STUDY ON PIPELINE COMPONENTS")
    print(f"Configuration\t\t\t\tTotal Topology Errors")
    print(f"Raw Warped Labels\t\t\t{final_topo[0]['total']}")
    print(f"+ Sector-based MYO/LV only\t\t{final_topo[1]['total']}")
    print(f"+ RV Attachment\t\t\t\t{final_topo[2]['total']}")
    print(f"+ EDT Hole-filling Guard (Full)\t\t{final_topo[3]['total']}")
    print("="*80 + "\n")
