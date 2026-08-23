import argparse
import os
import csv
import numpy as np
import nibabel as nib
from MergeBidirectionalPointCloudResults import save_bidirectional_gif, load_preprocessed_sequence

def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_npz", required=True)
    parser.add_argument("--predicted_nii", required=True)
    parser.add_argument("--labels_nii", required=True)
    parser.add_argument("--manifest_csv", required=True)
    parser.add_argument("--output_gif", required=True)
    parser.add_argument("--slice_axis", default="z")
    parser.add_argument("--gif_duration", type=float, default=0.35)
    return parser

def main():
    args = build_parser().parse_args()
    
    sequence, metadata = load_preprocessed_sequence(args.sequence_npz)
    labels = metadata.get("labels")
    label_available = metadata.get("label_available")
    
    # Load NIfTIs
    # NIfTI format is (X, Y, Z, T), we need to transpose to (T, Z, Y, X) to match sequence shape
    predicted = nib.load(args.predicted_nii).get_fdata().astype(np.float32)
    
    corrected_labels = nib.load(args.labels_nii).get_fdata().astype(np.int16)
    
    manifest_rows = []
    with open(args.manifest_csv, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # We only strictly need 'role' or 'direction'
            manifest_rows.append(row)
            
    # Ensure they match
    assert len(manifest_rows) == sequence.shape[0]

    save_bidirectional_gif(
        args.output_gif,
        sequence,
        predicted,
        corrected_labels,
        labels,
        label_available,
        manifest_rows,
        slice_axis=args.slice_axis,
        duration=args.gif_duration,
        label_name="Sector Corrected"
    )

if __name__ == "__main__":
    main()
