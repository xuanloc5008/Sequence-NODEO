"""Compute ventricular volume, displacement, and velocity from NODEO outputs.

This module applies the kinematic formulae used by the repository to the
current 4-D label sequence and ED-referenced material-point trajectory.

Repository conventions
----------------------
* Final labels are ``(T, X, Y, Z)`` or ``(X, Y, Z, T)`` with
  ``1=RV, 2=MYO, 3=LV``.
* ``pointcloud_trajectory.npz/states`` is ``(T, N, 3)`` in ``[-1, 1]``.
* Spatial units come from the NPZ ``voxel_spacing``; the generated NIfTI
  header is not a reliable source of physical spacing.
* Each directional trajectory is treated separately. ``ed_to_es`` uses ED as
  reference; ``es_to_ed`` uses ES as reference.
* Without frame timing metadata, velocity is reported in mm/frame.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from MyoStrainComputer import _cardiac_frame, _lv_centroid_3d
from RVMechanicsComputer import _normalised_to_mm


RV_LABEL = 1
MYO_LABEL = 2
LV_LABEL = 3
STRUCTURES = (
    ("all", 0),
    ("rv", RV_LABEL),
    ("myo", MYO_LABEL),
    ("lv", LV_LABEL),
)


def _ensure_txyz(labels: np.ndarray, spatial_shape: tuple[int, int, int]) -> np.ndarray:
    """Return labels in ``(T, X, Y, Z)`` order."""
    if labels.ndim != 4:
        raise ValueError(f"Expected 4-D labels, got {labels.shape}")
    if tuple(labels.shape[1:]) == spatial_shape:
        return labels
    if tuple(labels.shape[:3]) == spatial_shape:
        return np.moveaxis(labels, -1, 0)
    raise ValueError(
        f"Cannot align labels {labels.shape} with spatial shape {spatial_shape}"
    )


def _normalised_to_voxel(states: np.ndarray, spatial_shape: tuple[int, int, int]) -> np.ndarray:
    shape = np.asarray(spatial_shape, dtype=np.float64)
    return (np.asarray(states, dtype=np.float64) + 1.0) * 0.5 * (shape - 1.0)


def _unwrap_frame_indices(selected_frames: np.ndarray, total_frames: int) -> np.ndarray:
    """Make wrapped indices such as ``13,...,29,0`` strictly increasing."""
    frames = np.asarray(selected_frames, dtype=np.float64)
    unwrapped = frames.copy()
    offset = 0.0
    for index in range(1, frames.size):
        if frames[index] <= frames[index - 1]:
            offset += float(total_frames)
        unwrapped[index] += offset
    return unwrapped


def _load_time_axis(
    sequence_npz: Path,
    selected_frames: np.ndarray,
    total_frames: int,
    dt_ms: float | None,
) -> tuple[np.ndarray, str, str]:
    """Return time coordinates for one directional trajectory."""
    sequence = np.load(sequence_npz, allow_pickle=False)
    unwrapped_frames = _unwrap_frame_indices(selected_frames, total_frames)
    if dt_ms is not None:
        return unwrapped_frames * float(dt_ms) / 1000.0, "s", "mm/s"
    if "frame_times_ms" in sequence:
        full_ms = np.asarray(sequence["frame_times_ms"], dtype=np.float64)
        if full_ms.shape == (total_frames,):
            selected_ms = full_ms[selected_frames].copy()
            if full_ms.size > 1:
                cycle_ms = float(full_ms[-1] - full_ms[0] + np.median(np.diff(full_ms)))
                offset = 0.0
                for index in range(1, selected_ms.size):
                    if selected_frames[index] <= selected_frames[index - 1]:
                        offset += cycle_ms
                    selected_ms[index] += offset
            return selected_ms / 1000.0, "s", "mm/s"
    if "temporal_resolution_ms" in sequence:
        spacing_ms = float(sequence["temporal_resolution_ms"])
        return unwrapped_frames * spacing_ms / 1000.0, "s", "mm/s"

    # selected_frame_indices may contain gaps, so differentiate with respect to
    # the original frame coordinate rather than the local array index.
    return (
        unwrapped_frames,
        "frame",
        "mm/frame",
    )


def _time_gradient(values: np.ndarray, time_axis: np.ndarray) -> np.ndarray:
    """Finite difference with central interior and one-sided endpoints."""
    if values.shape[0] != time_axis.size:
        raise ValueError("Time axis and trajectory length do not match")
    if time_axis.size < 2:
        return np.zeros_like(values, dtype=np.float64)
    if np.any(np.diff(time_axis) <= 0):
        raise ValueError("Trajectory time/frame coordinate must be strictly increasing")
    edge_order = 2 if time_axis.size >= 3 else 1
    return np.gradient(values, time_axis, axis=0, edge_order=edge_order)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _structure_mask(source_labels: np.ndarray, label_id: int) -> np.ndarray:
    return source_labels > 0 if label_id == 0 else source_labels == label_id


def _volume_rows(
    patient_id: str,
    labels: np.ndarray,
    spacing: np.ndarray,
    frame_indices: np.ndarray,
    time_axis: np.ndarray,
    time_unit: str,
) -> list[dict]:
    voxel_ml = float(np.prod(spacing)) / 1000.0
    rows = []
    for trajectory_step, frame in enumerate(frame_indices):
        rows.append({
            "patient_id": patient_id,
            "trajectory_step": trajectory_step,
            "frame_index": int(frame),
            "time": float(time_axis[trajectory_step]),
            "time_unit": time_unit,
            "rv_volume_ml": float(np.count_nonzero(labels[frame] == RV_LABEL) * voxel_ml),
            "myo_volume_ml": float(np.count_nonzero(labels[frame] == MYO_LABEL) * voxel_ml),
            "lv_volume_ml": float(np.count_nonzero(labels[frame] == LV_LABEL) * voxel_ml),
        })
    return rows


def _kinematic_rows(
    patient_id: str,
    frame_indices: np.ndarray,
    time_axis: np.ndarray,
    time_unit: str,
    velocity_unit: str,
    source_labels: np.ndarray,
    displacement: np.ndarray,
    displacement_components: np.ndarray,
    velocity: np.ndarray,
    velocity_components: np.ndarray,
) -> list[dict]:
    disp_mag = np.linalg.norm(displacement, axis=-1)
    speed = np.linalg.norm(velocity, axis=-1)
    rows: list[dict] = []
    for structure, label_id in STRUCTURES:
        mask = _structure_mask(source_labels, label_id)
        if not np.any(mask):
            continue
        for local_t, frame_index in enumerate(frame_indices):
            d = disp_mag[local_t, mask]
            s = speed[local_t, mask]
            dc = displacement_components[local_t, mask]
            vc = velocity_components[local_t, mask]
            rows.append({
                "patient_id": patient_id,
                "trajectory_step": local_t,
                "frame_index": int(frame_index),
                "time": float(time_axis[local_t]),
                "time_unit": time_unit,
                "velocity_unit": velocity_unit,
                "structure": structure,
                "label_id": label_id,
                "n_points": int(mask.sum()),
                "mean_displacement_mm": float(d.mean()),
                "max_displacement_mm": float(d.max()),
                "mean_radial_displacement_mm": float(dc[:, 0].mean()),
                "mean_circumferential_displacement_mm": float(dc[:, 1].mean()),
                "mean_longitudinal_displacement_mm": float(dc[:, 2].mean()),
                "mean_speed": float(s.mean()),
                "max_speed": float(s.max()),
                "mean_radial_velocity": float(vc[:, 0].mean()),
                "mean_circumferential_velocity": float(vc[:, 1].mean()),
                "mean_longitudinal_velocity": float(vc[:, 2].mean()),
            })
    return rows


def _summary(
    patient_id: str,
    direction: str,
    volume_rows: list[dict],
    kinematic_rows: list[dict],
    velocity_unit: str,
) -> dict:
    lv = np.asarray([row["lv_volume_ml"] for row in volume_rows])
    rv = np.asarray([row["rv_volume_ml"] for row in volume_rows])
    result: dict = {
        "patient_id": patient_id,
        "direction": direction,
        "reference_phase": "ED" if direction == "ed_to_es" else "ES",
        "velocity_unit": velocity_unit,
        "start_frame": int(volume_rows[0]["frame_index"]),
        "end_frame": int(volume_rows[-1]["frame_index"]),
        "lv_start_volume_ml": float(lv[0]),
        "lv_end_volume_ml": float(lv[-1]),
        "rv_start_volume_ml": float(rv[0]),
        "rv_end_volume_ml": float(rv[-1]),
        "structures": {},
    }
    if direction == "ed_to_es":
        result["lv_ejection_fraction_percent"] = float(100.0 * (lv[0] - lv[-1]) / lv[0])
        result["rv_ejection_fraction_percent"] = float(100.0 * (rv[0] - rv[-1]) / rv[0])
    for structure, _ in STRUCTURES:
        rows = [row for row in kinematic_rows if row["structure"] == structure]
        if not rows:
            continue
        structure_summary = {}
        for column in (
            "mean_radial_velocity",
            "mean_circumferential_velocity",
            "mean_longitudinal_velocity",
        ):
            values = np.asarray([row[column] for row in rows])
            peak_index = int(np.argmax(np.abs(values)))
            structure_summary[f"peak_abs_{column}"] = float(abs(values[peak_index]))
            structure_summary[f"peak_abs_{column}_frame"] = int(rows[peak_index]["frame_index"])
            structure_summary[f"signed_{column}_at_peak_abs"] = float(values[peak_index])
        result["structures"][structure] = structure_summary
    return result


def _plot_outputs(
    output_dir: Path,
    direction: str,
    volume_rows: list[dict],
    kinematic_rows: list[dict],
    velocity_unit: str,
) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    steps = np.asarray([row["trajectory_step"] for row in volume_rows])
    frame_labels = [str(row["frame_index"]) for row in volume_rows]
    direction_title = "ED → ES" if direction == "ed_to_es" else "ES → ED"
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(steps, [r["lv_volume_ml"] for r in volume_rows], "o-", label="LV cavity")
    ax.plot(steps, [r["rv_volume_ml"] for r in volume_rows], "o-", label="RV cavity")
    ax.plot(steps, [r["myo_volume_ml"] for r in volume_rows], "o-", label="MYO label")
    ax.set(
        xlabel="Original frame",
        ylabel="Volume (mL)",
        title=f"4-D ventricular volume curves — {direction_title}",
    )
    ax.set_xticks(steps)
    ax.set_xticklabels(frame_labels)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = output_dir / "volume_curves.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    saved.append(path)

    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    for structure in ("rv", "myo", "lv"):
        rows = [r for r in kinematic_rows if r["structure"] == structure]
        if not rows:
            continue
        x = [r["trajectory_step"] for r in rows]
        axes[0].plot(x, [r["mean_displacement_mm"] for r in rows], "o-", label=structure.upper())
        axes[1].plot(x, [r["mean_speed"] for r in rows], "o-", label=structure.upper())
    reference = "ED" if direction == "ed_to_es" else "ES"
    axes[0].set(ylabel="Mean |u| (mm)", title=f"{reference}-referenced displacement — {direction_title}")
    axes[1].set(xlabel="Original frame", ylabel=f"Mean speed ({velocity_unit})", title="Velocity magnitude")
    axes[1].set_xticks(steps)
    axes[1].set_xticklabels(frame_labels)
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    path = output_dir / "displacement_and_speed.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    saved.append(path)

    myo_rows = [r for r in kinematic_rows if r["structure"] == "myo"]
    if myo_rows:
        fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
        x = [r["trajectory_step"] for r in myo_rows]
        component_names = (
            ("radial", "tab:red"),
            ("circumferential", "tab:blue"),
            ("longitudinal", "tab:green"),
        )
        for name, color in component_names:
            axes[0].plot(x, [r[f"mean_{name}_displacement_mm"] for r in myo_rows], "o-", color=color, label=name)
            axes[1].plot(x, [r[f"mean_{name}_velocity"] for r in myo_rows], "o-", color=color, label=name)
        axes[0].set(ylabel="Displacement (mm)", title=f"MYO cardiac-coordinate displacement — {direction_title}")
        axes[1].set(xlabel="Original frame", ylabel=f"Velocity ({velocity_unit})", title="MYO cardiac-coordinate velocity")
        axes[1].set_xticks(steps)
        axes[1].set_xticklabels(frame_labels)
        for ax in axes:
            ax.axhline(0.0, color="black", linewidth=0.8)
            ax.grid(alpha=0.25)
            ax.legend()
        fig.tight_layout()
        path = output_dir / "myo_cardiac_components.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        saved.append(path)
    return saved


def _compute_direction(
    patient_id: str,
    direction: str,
    sequence_npz: Path,
    trajectory_npz: Path,
    labels: np.ndarray,
    output_dir: Path,
    dt_ms: float | None,
) -> dict:
    """Compute one direction without mixing its frames with the other branch."""
    trajectory = np.load(trajectory_npz, allow_pickle=False)
    states = np.asarray(trajectory["states"], dtype=np.float64)
    source_labels = np.asarray(trajectory["source_sample_labels"], dtype=np.int16)
    selected_frames = np.asarray(trajectory["selected_frame_indices"], dtype=np.int32)
    spatial_shape = tuple(int(v) for v in trajectory["spatial_shape"])
    spacing = np.asarray(trajectory["voxel_spacing"], dtype=np.float64)
    if tuple(labels.shape[1:]) != spatial_shape:
        raise ValueError(
            f"Trajectory spatial shape {spatial_shape} does not match labels {labels.shape[1:]}"
        )
    if states.shape[0] != selected_frames.size:
        raise ValueError("Trajectory states and selected frame indices do not match")

    trajectory_time, time_unit, velocity_unit = _load_time_axis(
        sequence_npz, selected_frames, labels.shape[0], dt_ms
    )

    positions_mm = _normalised_to_mm(states, spatial_shape, spacing).astype(np.float64)
    displacement = positions_mm - positions_mm[0:1]
    velocity = _time_gradient(positions_mm, trajectory_time)

    # The repo's cardiac basis uses z as the long axis and defines radial as
    # outward from the LV centroid in the short-axis plane. Freeze the basis at
    # this branch's reference phase (ED or ES) for material-point projections.
    reference_frame = int(selected_frames[0])
    centroid_vox = _lv_centroid_3d(labels[reference_frame])
    points_reference_vox = _normalised_to_voxel(states[0], spatial_shape)
    e_r, e_c, e_l = _cardiac_frame(points_reference_vox, centroid_vox, spacing)
    basis = np.stack((e_r, e_c, e_l), axis=1).astype(np.float64)  # (N, 3_basis, 3_xyz)
    displacement_components = np.einsum("tnj,nkj->tnk", displacement, basis)
    velocity_components = np.einsum("tnj,nkj->tnk", velocity, basis)

    volume_rows = _volume_rows(
        patient_id, labels, spacing, selected_frames, trajectory_time, time_unit
    )
    kinematic_rows = _kinematic_rows(
        patient_id,
        selected_frames,
        trajectory_time,
        time_unit,
        velocity_unit,
        source_labels,
        displacement,
        displacement_components,
        velocity,
        velocity_components,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    volume_csv = output_dir / "ventricular_volume_curve.csv"
    kinematic_csv = output_dir / "point_kinematics_summary.csv"
    arrays_npz = output_dir / "point_kinematics_arrays.npz"
    summary_json = output_dir / "kinematics_summary.json"
    _write_csv(volume_csv, volume_rows)
    _write_csv(kinematic_csv, kinematic_rows)
    np.savez_compressed(
        arrays_npz,
        selected_frame_indices=selected_frames,
        time=trajectory_time,
        time_unit=np.asarray(time_unit),
        velocity_unit=np.asarray(velocity_unit),
        positions_mm=positions_mm.astype(np.float32),
        displacement_mm=displacement.astype(np.float32),
        displacement_magnitude_mm=np.linalg.norm(displacement, axis=-1).astype(np.float32),
        velocity=velocity.astype(np.float32),
        speed=np.linalg.norm(velocity, axis=-1).astype(np.float32),
        cardiac_basis=basis.astype(np.float32),
        displacement_components_rcl=displacement_components.astype(np.float32),
        velocity_components_rcl=velocity_components.astype(np.float32),
        source_sample_labels=source_labels,
        voxel_spacing_mm=spacing.astype(np.float32),
    )
    summary = _summary(patient_id, direction, volume_rows, kinematic_rows, velocity_unit)
    with summary_json.open("w") as stream:
        json.dump(summary, stream, indent=2)
    plot_paths = _plot_outputs(
        output_dir, direction, volume_rows, kinematic_rows, velocity_unit
    )

    return {
        "direction": direction,
        "reference_phase": "ED" if direction == "ed_to_es" else "ES",
        "trajectory_path": str(trajectory_npz),
        "volume_csv": str(volume_csv),
        "kinematic_csv": str(kinematic_csv),
        "arrays_npz": str(arrays_npz),
        "summary_json": str(summary_json),
        "plots": [str(path) for path in plot_paths],
        "velocity_unit": velocity_unit,
    }


def compute_patient(
    patient_dir: Path,
    output_dir: Path,
    dt_ms: float | None = None,
    requested_direction: str = "both",
) -> dict:
    patient_dir = patient_dir.resolve()
    patient_id = patient_dir.name
    sequence_npz = patient_dir / "preprocessed" / f"{patient_id}_sequence.npz"
    merged_dir = patient_dir / "results" / "bidirectional_merged" / patient_id
    label_path = merged_dir / "final_labels_sequence_sector_corrected.nii.gz"
    if not label_path.exists():
        label_path = merged_dir / "final_labels_sequence.nii.gz"

    for path in (sequence_npz, label_path):
        if not path.exists():
            raise FileNotFoundError(path)

    sequence = np.load(sequence_npz, allow_pickle=False)
    expected_spatial_shape = tuple(int(v) for v in sequence["sequence"].shape[1:])
    labels_raw = nib.load(label_path).get_fdata().astype(np.int16)
    labels = _ensure_txyz(labels_raw, expected_spatial_shape)

    directions = ("ed_to_es", "es_to_ed") if requested_direction == "both" else (requested_direction,)
    branch_results: dict[str, dict] = {}
    missing_directions: list[str] = []
    for direction in directions:
        trajectory_npz = (
            patient_dir / "results" / direction / patient_id / "pointcloud_trajectory.npz"
        )
        if not trajectory_npz.exists():
            if requested_direction == "both" and direction == "es_to_ed":
                missing_directions.append(direction)
                continue
            raise FileNotFoundError(trajectory_npz)
        branch_results[direction] = _compute_direction(
            patient_id=patient_id,
            direction=direction,
            sequence_npz=sequence_npz,
            trajectory_npz=trajectory_npz,
            labels=labels,
            output_dir=output_dir / direction,
            dt_ms=dt_ms,
        )

    return {
        "patient_id": patient_id,
        "label_path": str(label_path),
        "branches": branch_results,
        "missing_directions": missing_directions,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Apply 4-D volume/displacement/velocity formulae to a NODEO patient."
    )
    parser.add_argument("--patient-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: <patient-dir>/mechanics/four_d_kinematics",
    )
    parser.add_argument(
        "--dt-ms",
        type=float,
        default=None,
        help="Temporal spacing in ms. If omitted and metadata is absent, velocity is mm/frame.",
    )
    parser.add_argument(
        "--direction",
        choices=("ed_to_es", "es_to_ed", "both"),
        default="both",
        help="Direction to compute. Default: both; ES->ED is skipped if absent.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = args.output_dir or args.patient_dir / "mechanics" / "four_d_kinematics"
    result = compute_patient(
        args.patient_dir,
        output_dir,
        dt_ms=args.dt_ms,
        requested_direction=args.direction,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
