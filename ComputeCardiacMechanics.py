"""ComputeCardiacMechanics — entry point for the full cardiac mechanics pipeline.

Usage
-----
Single merge-result directory::

    python ComputeCardiacMechanics.py \\
        --sequence_npz     /data/patient001_sequence.npz \\
        --merge_dir        /results/merge/patient001/ \\
        --trajectory_dir   /results/ed_to_es/patient001/ \\
        --df_dir           /results/merge/patient001/ \\
        --output_dir       /results/mechanics/patient001/

Batch (one patient per line in a text file, or multiple ``--sequence_npz``)::

    python ComputeCardiacMechanics.py \\
        --batch_list patients.txt \\
        --merge_root /results/merge/ \\
        --traj_root  /results/ed_to_es/ \\
        --output_root /results/mechanics/

Pipeline (single patient)
-------------------------
1. Load ``final_labels_sequence.nii.gz``         ← merge_dir
2. Load ``pointcloud_trajectory.npz``            ← trajectory_dir
3. Load ``df_t*.nii.gz``                         ← df_dir
4. MaterialPointAssignment → confidence [T, N]
5. CardiacRegionLabeling   → region_id [N]
6. RVMechanicsComputer     → rv_regional_mechanics.csv
7. MyoStrainComputer       → myo_sector_strain.csv
8. TimeToPeakExtractor     → time_to_peak.csv
9. CycleRecoveryEvaluator  → cycle_recovery_metrics.csv
10. MechanicsUncertainty   → mechanics_uncertainty.csv
11. Render GIF maps (optional)
"""

from __future__ import annotations

import argparse
import os
import time

import nibabel as nib
import numpy as np

from CardiacRegionLabeling import label_regions, save_point_region_assignments
from CycleRecoveryEvaluator import evaluate_cycle_recovery, save_cycle_recovery
from MaterialPointAssignment import assign_points, load_trajectory, save_assignment_summary
from MechanicsUncertainty import compute_mechanics_uncertainty, save_mechanics_uncertainty
from MyoStrainComputer import (
    build_region_id_volume,
    compute_myo_strain_sequence,
    load_all_displacement_fields,
    save_myo_strain,
)
from RVMechanicsComputer import compute_rv_region_mechanics, save_rv_mechanics
from TimeToPeakExtractor import extract_time_to_peak, save_time_to_peak


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _load_labels_4d(path: str) -> np.ndarray:
    """Load a 4-D NIfTI label sequence."""
    data = nib.load(path).get_fdata().astype(np.int16)
    if data.ndim == 4:
        return data
    raise ValueError("Expected 4-D NIfTI, got shape %s in %s" % (data.shape, path))


def _ensure_TXYZ(labels: np.ndarray, expected_spatial_shape: tuple[int, ...] | None = None) -> np.ndarray:
    """Ensure 4-D labels array is in (T, X, Y, Z) layout."""
    if labels.ndim != 4:
        raise ValueError("Expected 4-D array, got shape %s" % (labels.shape,))
    if expected_spatial_shape is not None:
        expected_spatial_shape = tuple(expected_spatial_shape)
        if labels.shape[1:] == expected_spatial_shape:
            return labels  # Already (T, X, Y, Z)
        if labels.shape[:3] == expected_spatial_shape:
            return np.moveaxis(labels, -1, 0)  # Convert (X, Y, Z, T) -> (T, X, Y, Z)
    # Heuristic fallback: if dim 0 is smallest, assume already (T, X, Y, Z)
    if labels.shape[0] < labels.shape[1] and labels.shape[0] < labels.shape[2]:
        return labels
    return np.moveaxis(labels, -1, 0)


def _frame_times_ms(sequence_npz_path: str, frame_indices: np.ndarray) -> np.ndarray | None:
    """Try to load per-frame timing in ms from the NPZ file."""
    try:
        data = np.load(sequence_npz_path, allow_pickle=False)
        if "frame_times_ms" in data:
            times = data["frame_times_ms"].astype(np.float64)
            # Remap to selected indices
            return times[frame_indices] if len(times) > max(frame_indices) else None
        if "temporal_resolution_ms" in data:
            dt = float(data["temporal_resolution_ms"])
            return frame_indices.astype(np.float64) * dt
    except Exception:
        pass
    return None


def _normalised_to_voxel(states: np.ndarray, spatial_shape: tuple) -> np.ndarray:
    """Convert normalised [-1,1]³ to voxel float coords."""
    shape = np.asarray(spatial_shape, dtype=np.float64)
    return ((np.asarray(states, dtype=np.float64) + 1.0) / 2.0 * (shape - 1)).astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# Single-patient pipeline
# ──────────────────────────────────────────────────────────────────────────────

def run_patient(
        sequence_npz: str,
        merge_dir: str,
        trajectory_dir: str,
        df_dir: str,
        output_dir: str,
        n_circ_sectors: int = 6,
        n_long_levels: int = 3,
        sigma_mm: float = 5.0,
        skip_strain: bool = False,
        skip_gif: bool = False) -> dict:
    """Run the full cardiac mechanics pipeline for one patient.

    Returns
    -------
    dict of output file paths.
    """
    t0 = time.time()
    os.makedirs(output_dir, exist_ok=True)

    # ── 1. Trajectory ────────────────────────────────────────────────────────
    traj_path = os.path.join(trajectory_dir, "pointcloud_trajectory.npz")
    print("[1/9] Loading trajectory: %s" % traj_path)
    traj = load_trajectory(traj_path)
    states = traj["states"]                           # (T_traj, N, 3)
    source_labels = traj["source_sample_labels"]      # (N,)
    traj_frame_indices = traj["selected_frame_indices"]  # (T_traj,)
    voxel_spacing = traj["voxel_spacing"]             # (3,)
    spatial_shape = traj["spatial_shape"]             # (X, Y, Z)
    print("      States: %s  N_points=%d  spatial_shape=%s  voxel_spacing=%s"
          % (states.shape, states.shape[1], spatial_shape, voxel_spacing.tolist()))

    # ── 2. Labels ────────────────────────────────────────────────────────────
    labels_path = os.path.join(merge_dir, "final_labels_sequence.nii.gz")
    if not os.path.exists(labels_path):
        # Fallback to raw merged labels
        labels_path = os.path.join(merge_dir, "merged_labels_sequence.nii.gz")
    print("[2/9] Loading labels: %s" % labels_path)
    labels_nifti = _load_labels_4d(labels_path)
    labels_4d = _ensure_TXYZ(labels_nifti, expected_spatial_shape=spatial_shape)   # (T, X, Y, Z)
    T, X, Y, Z = labels_4d.shape
    spatial_shape = (X, Y, Z)
    print("      Labels shape: %s (T=%d)" % (labels_4d.shape, T))

    # Align T dimension: trajectory may cover fewer frames than labels
    T_traj = states.shape[0]

    # Full-cycle labels indexed by trajectory frame indices
    labels_traj = labels_4d[traj_frame_indices]       # (T_traj, X, Y, Z)

    # ── 3. Material point assignment ─────────────────────────────────────────
    print("[3/9] Assigning material points to anatomical masks …")
    assignment = assign_points(
        states, labels_traj, source_labels,
        spatial_shape=spatial_shape,
        voxel_spacing=voxel_spacing,
        sigma_mm=sigma_mm,
    )
    assignment_csv = save_assignment_summary(output_dir, assignment, traj_frame_indices)
    print("      Saved: %s" % assignment_csv)

    # ── 4. Region labeling at ED ─────────────────────────────────────────────
    print("[4/9] Labeling cardiac regions at ED …")
    label_ed = labels_4d[int(traj_frame_indices[0])]  # (X, Y, Z)
    region_result = label_regions(
        label_ed, states, source_labels, spatial_shape,
        n_circ_sectors=n_circ_sectors,
        n_long_levels=n_long_levels,
    )
    region_csv = save_point_region_assignments(
        output_dir, region_result,
        n_circ_sectors=n_circ_sectors,
        n_long_levels=n_long_levels,
    )
    print("      Saved: %s" % region_csv)

    # ── 5. RV mechanics ──────────────────────────────────────────────────────
    print("[5/9] Computing RV regional mechanics …")
    rv_rows = compute_rv_region_mechanics(
        states=states,
        region_id=region_result["region_id"],
        source_labels=source_labels,
        point_confidence=assignment["point_confidence"],
        spatial_shape=spatial_shape,
        voxel_spacing=voxel_spacing,
        frame_indices=traj_frame_indices,
    )
    rv_csv = save_rv_mechanics(output_dir, rv_rows)
    print("      Saved: %s  (%d rows)" % (rv_csv, len(rv_rows)))

    # ── 6. MYO strain ────────────────────────────────────────────────────────
    myo_csv = None
    if not skip_strain:
        print("[6/9] Computing MYO strain from displacement fields …")
        try:
            df_fields = load_all_displacement_fields(df_dir)
            # Voxel coords of points at ED
            pts_ed_vox = _normalised_to_voxel(states[0], spatial_shape)  # (N, 3)

            # Build region_id volume at ED from material points
            # (used by strain computer for per-voxel sector assignment)
            region_ed_vol = build_region_id_volume(
                label_ed, pts_ed_vox, region_result["myo_region_id"]
            )

            # df_fields covers T_traj-1 frames (no field at ED)
            # Align with labels_traj
            n_fields = min(len(df_fields), T_traj - 1)
            myo_rows = compute_myo_strain_sequence(
                displacement_fields=df_fields[:n_fields],
                labels_4d=labels_traj,
                point_voxel_coords_ed=pts_ed_vox,
                region_id_points=region_result["myo_region_id"],
                voxel_spacing=voxel_spacing,
                frame_indices=traj_frame_indices,
            )
            myo_csv = save_myo_strain(output_dir, myo_rows)
            print("      Saved: %s  (%d rows)" % (myo_csv, len(myo_rows)))
        except FileNotFoundError as exc:
            print("      [WARN] Skipping MYO strain: %s" % exc)
    else:
        print("[6/9] Skipping MYO strain (--skip_strain).")

    # ── 7. Time-to-peak ──────────────────────────────────────────────────────
    print("[7/9] Extracting time-to-peak …")
    frame_times = _frame_times_ms(sequence_npz, traj_frame_indices)
    ttp_rows = extract_time_to_peak(
        rv_mechanics_path=rv_csv,
        myo_strain_path=myo_csv,
        frame_times_ms=frame_times,
    )
    ttp_csv = save_time_to_peak(output_dir, ttp_rows)
    print("      Saved: %s  (%d rows)" % (ttp_csv, len(ttp_rows)))

    # ── 8. Cycle recovery ────────────────────────────────────────────────────
    print("[8/9] Evaluating end-of-cycle recovery …")
    last_field = None
    if not skip_strain:
        try:
            df_fields_all = load_all_displacement_fields(df_dir)
            if df_fields_all:
                last_field = df_fields_all[-1]
        except FileNotFoundError:
            pass
    recovery_metrics = evaluate_cycle_recovery(
        states=states,
        labels_4d=labels_traj,
        spatial_shape=spatial_shape,
        voxel_spacing=voxel_spacing,
        last_displacement_field=last_field,
    )
    recovery_csv = save_cycle_recovery(output_dir, recovery_metrics)
    print("      Saved: %s" % recovery_csv)
    print("      closure_error=%.3f mm | dice_myo=%.4f | myo_vol_recovery=%.4f"
          % (recovery_metrics.get("point_cloud_closure_error_mm", float("nan")),
             recovery_metrics.get("label_dice_myo", float("nan")),
             recovery_metrics.get("myo_volume_recovery", float("nan"))))

    # ── 9. Uncertainty ───────────────────────────────────────────────────────
    print("[9/9] Aggregating mechanics uncertainty …")
    topo_unc_path = os.path.join(
        merge_dir, "merged_pointcloud_topology_uncertainty.csv"
    )
    unc_rows = compute_mechanics_uncertainty(
        point_confidence=assignment["point_confidence"],
        frame_indices=traj_frame_indices,
        topology_uncertainty_path=topo_unc_path if os.path.exists(topo_unc_path) else None,
    )
    unc_csv = save_mechanics_uncertainty(output_dir, unc_rows)
    # ── 10. Render Plots ─────────────────────────────────────────────────────
    if not skip_gif:
        print("[10/10] Rendering mechanics & strain charts …")
        from PlotCardiacMechanics import plot_all_mechanics
        saved_plots = plot_all_mechanics(output_dir)
        for name, path in saved_plots.items():
            print("       Saved plot: %s" % path)

    elapsed = time.time() - t0
    print("\n--- Cardiac mechanics complete in %.1f s ---" % elapsed)
    print("    Output dir: %s" % output_dir)

    return {
        "output_dir": output_dir,
        "point_assignment_summary": assignment_csv,
        "point_region_assignments": region_csv,
        "rv_regional_mechanics": rv_csv,
        "myo_sector_strain": myo_csv,
        "time_to_peak": ttp_csv,
        "cycle_recovery_metrics": recovery_csv,
        "mechanics_uncertainty": unc_csv,
    }


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compute 4D cardiac mechanics and strain from PointODE outputs."
    )
    # Single-patient mode
    p.add_argument(
        "--sequence_npz", type=str, default=None,
        help="Path to preprocessed sequence NPZ (for frame timing lookup).",
    )
    p.add_argument(
        "--merge_dir", type=str, default=None,
        help="Directory containing final_labels_sequence.nii.gz and "
             "merged_pointcloud_topology_uncertainty.csv.",
    )
    p.add_argument(
        "--trajectory_dir", type=str, default=None,
        help="Directory containing pointcloud_trajectory.npz. "
             "Defaults to --merge_dir if not set.",
    )
    p.add_argument(
        "--df_dir", type=str, default=None,
        help="Directory containing df_t*.nii.gz displacement fields. "
             "Defaults to --trajectory_dir.",
    )
    p.add_argument(
        "--output_dir", type=str, default=None,
        help="Output directory for mechanics CSVs.",
    )

    # Region decomposition
    p.add_argument(
        "--n_circ_sectors", type=int, default=6,
        help="Number of MYO circumferential sectors (default: 6).",
    )
    p.add_argument(
        "--n_long_levels", type=int, default=3,
        help="Number of longitudinal MYO levels: apex/mid/base (default: 3).",
    )
    p.add_argument(
        "--sigma_mm", type=float, default=5.0,
        help="Gaussian sigma (mm) for point-to-mask confidence decay (default: 5).",
    )

    # Optional flags
    p.add_argument(
        "--skip_strain", action="store_true",
        help="Skip MYO strain computation (faster, omits myo_sector_strain.csv).",
    )
    p.add_argument(
        "--skip_gif", action="store_true",
        help="Skip GIF visualization output.",
    )
    return p


def main(args: argparse.Namespace) -> None:
    if args.merge_dir is None:
        raise ValueError("--merge_dir is required for single-patient mode.")
    if args.output_dir is None:
        args.output_dir = os.path.join(args.merge_dir, "mechanics")

    trajectory_dir = args.trajectory_dir or args.merge_dir
    df_dir = args.df_dir or trajectory_dir
    sequence_npz = args.sequence_npz or ""

    run_patient(
        sequence_npz=sequence_npz,
        merge_dir=args.merge_dir,
        trajectory_dir=trajectory_dir,
        df_dir=df_dir,
        output_dir=args.output_dir,
        n_circ_sectors=args.n_circ_sectors,
        n_long_levels=args.n_long_levels,
        sigma_mm=args.sigma_mm,
        skip_strain=args.skip_strain,
        skip_gif=args.skip_gif,
    )


if __name__ == "__main__":
    main(build_parser().parse_args())
