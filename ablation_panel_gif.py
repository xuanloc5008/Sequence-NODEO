import os
import sys
import csv
import numpy as np
import nibabel as nib
import warnings

sys.path.append("/Users/xuanloc/Documents/NODE/NODEO-DIR")
from AblationSectorCorrect import correct_label_sequence
from MergeBidirectionalPointCloudResults import save_bidirectional_gif
from SequentialRegistration import load_preprocessed_sequence

warnings.filterwarnings("ignore")
os.environ["MPLCONFIGDIR"] = "/tmp/mplconfig"

def read_manifest(manifest_path):
    rows = []
    with open(manifest_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows

if __name__ == "__main__":
    base_dir = "/Users/xuanloc/Documents/NODE/NODEO-DIR/nodeo-test-set/patient105"
    seq_npz = os.path.join(base_dir, "preprocessed", "patient105_sequence.npz")
    merged_dir = os.path.join(base_dir, "results", "bidirectional_merged", "patient105")
    
    sequence, metadata = load_preprocessed_sequence(seq_npz)
    labels = metadata.get("labels")
    label_available = metadata.get("label_available")
    
    target_nii = nib.load(os.path.join(merged_dir, "merged_target_sequence.nii.gz"))
    predicted_nii = nib.load(os.path.join(merged_dir, "merged_predicted_sequence.nii.gz"))
    raw_nii = nib.load(os.path.join(merged_dir, "merged_labels_sequence.nii.gz"))
    
    target = np.asarray(target_nii.dataobj)
    predicted = np.asarray(predicted_nii.dataobj)
    raw_labels = np.asarray(raw_nii.dataobj)
    
    manifest_rows = read_manifest(os.path.join(merged_dir, "merge_manifest.csv"))
    
    # Scenario A
    print("Running Scenario A: No sector correction, Contour smoothing ON")
    corrected_A, _, _ = correct_label_sequence(
        raw_labels,
        enable_sector_correction=False,
        enable_contour_smoothing=True,
        enforce_rv_myo_attachment=False,
        enforce_edt_hole_filling=False,
    )
    
    save_bidirectional_gif(
        "/Users/xuanloc/.gemini/antigravity/brain/eb6e9b48-1d05-4f98-a04e-804e56edb81d/panel_scenario_A_no_sector_yes_smooth.gif",
        target, predicted, corrected_A, labels, label_available, manifest_rows,
        slice_axis="z", slice_index=None, duration=0.35, overlay_alpha=0.45, contour_only=False,
        label_name="No Sector, Yes Smooth"
    )
    
    # Scenario B
    print("Running Scenario B: Sector correction ON, No contour smoothing")
    corrected_B, _, _ = correct_label_sequence(
        raw_labels,
        enable_sector_correction=True,
        enable_contour_smoothing=False,
        enforce_rv_myo_attachment=False,
        enforce_edt_hole_filling=False,
    )
    
    save_bidirectional_gif(
        "/Users/xuanloc/.gemini/antigravity/brain/eb6e9b48-1d05-4f98-a04e-804e56edb81d/panel_scenario_B_yes_sector_no_smooth.gif",
        target, predicted, corrected_B, labels, label_available, manifest_rows,
        slice_axis="z", slice_index=None, duration=0.35, overlay_alpha=0.45, contour_only=False,
        label_name="Yes Sector, No Smooth"
    )
    print("Done generating 2x3 panel GIFs for Scenarios A and B.")
