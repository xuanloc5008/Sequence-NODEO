"""Generate paper-style myocardial strain results for one NODEO patient.

The analysis uses the final post-processed 4-D labels and the ED-to-ES NODEO
backward displacement fields.  ED is the Lagrangian reference, and only the
systolic interval from ED through ES is analyzed.  Following the convention
already used by MyoStrainComputer, the forward displacement is approximated by
the negative backward displacement.

Outputs include global and 18-sector Green-Lagrange strain curves, bull's-eye
maps, label-geometry validation curves, LV volumes, and deformation QC.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.patches import Wedge
import nibabel as nib
import numpy as np
from scipy import ndimage


MYO_LABEL = 2
LV_LABEL = 3


def _load_field(path: Path) -> np.ndarray:
    data = nib.load(path).get_fdata().astype(np.float32)
    if data.ndim == 5 and data.shape[3] == 1 and data.shape[4] == 3:
        data = data[:, :, :, 0, :]
    if data.ndim != 4 or data.shape[-1] != 3:
        raise ValueError(f"Unexpected displacement shape {data.shape}: {path}")
    return data


def _load_systolic_backward_fields(
    patient_dir: Path,
    spatial_shape: tuple[int, int, int],
    es_frame: int,
) -> list[np.ndarray]:
    """Return ED-referenced backward fields for frames ED through ES."""
    ed_dir = patient_dir / "results" / "ed_to_es" / patient_dir.name
    fields = [np.zeros(spatial_shape + (3,), dtype=np.float32)]
    for frame in range(1, es_frame + 1):
        fields.append(_load_field(ed_dir / f"df_t{frame:03d}.nii.gz"))
    return fields


def _lv_centroids_per_slice(label_ed: np.ndarray) -> np.ndarray:
    z_size = label_ed.shape[2]
    centroids = np.full((z_size, 2), np.nan, dtype=np.float64)
    for z_index in range(z_size):
        plane = label_ed[:, :, z_index]
        coords = np.argwhere(plane == LV_LABEL)
        if not len(coords):
            coords = np.argwhere(plane == MYO_LABEL)
        if len(coords):
            centroids[z_index] = coords.mean(axis=0)
    for axis in range(2):
        valid = np.isfinite(centroids[:, axis])
        centroids[:, axis] = np.interp(
            np.arange(z_size), np.flatnonzero(valid), centroids[valid, axis]
        )
    return centroids


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _strain_from_backward_field(
    backward_vox: np.ndarray,
    label_target: np.ndarray,
    label_ed: np.ndarray,
    spacing: np.ndarray,
    centroids: np.ndarray,
    smoothing_sigma: tuple[float, float, float],
) -> tuple[dict, list[dict]]:
    spatial_shape = label_target.shape
    grid = np.stack(
        np.meshgrid(
            *[np.arange(size, dtype=np.float32) for size in spatial_shape],
            indexing="ij",
        ),
        axis=-1,
    )

    smooth_back = np.stack(
        [
            ndimage.gaussian_filter(
                backward_vox[..., component], smoothing_sigma, mode="nearest"
            )
            for component in range(3)
        ],
        axis=-1,
    ).astype(np.float32)

    # NODEO stores backward displacement in voxel units.  Convert components
    # to millimeters before differentiating in physical coordinates.
    forward_mm = -smooth_back * spacing.reshape((1, 1, 1, 3))
    deformation_gradient = np.zeros(spatial_shape + (3, 3), dtype=np.float32)
    for component in range(3):
        for axis in range(3):
            deformation_gradient[..., component, axis] = np.gradient(
                forward_mm[..., component], spacing[axis], axis=axis
            )
        deformation_gradient[..., component, component] += 1.0

    ftf = np.einsum(
        "...ji,...jk->...ik", deformation_gradient, deformation_gradient
    )
    strain_tensor = 0.5 * (ftf - np.eye(3, dtype=np.float32))
    det_f = np.linalg.det(deformation_gradient)

    reference_coords = grid + smooth_back
    reference_z = np.clip(
        np.rint(reference_coords[..., 2]).astype(int), 0, spatial_shape[2] - 1
    )
    dx = (reference_coords[..., 0] - centroids[reference_z, 0]) * spacing[0]
    dy = (reference_coords[..., 1] - centroids[reference_z, 1]) * spacing[1]
    radius = np.hypot(dx, dy)
    safe_radius = np.maximum(radius, 1e-6)
    radial = np.stack(
        [dx / safe_radius, dy / safe_radius, np.zeros_like(radius)], axis=-1
    )
    circumferential = np.stack(
        [-radial[..., 1], radial[..., 0], np.zeros_like(radius)], axis=-1
    )
    def project(direction: np.ndarray) -> np.ndarray:
        return np.einsum(
            "...i,...ij,...j->...", direction, strain_tensor, direction
        )

    components = {
        "E_rr": project(radial),
        "E_cc": project(circumferential),
    }

    myo_mask = label_target == MYO_LABEL
    valid = (
        myo_mask
        & np.isfinite(det_f)
        & (det_f > 0.0)
        & (det_f < 4.0)
        & (radius > 1.0)
    )
    for value in components.values():
        valid &= np.isfinite(value) & (value > -0.8) & (value < 2.0)

    myo_ed_coords = np.argwhere(label_ed == MYO_LABEL)
    z_min = float(myo_ed_coords[:, 2].min())
    z_max = float(myo_ed_coords[:, 2].max())
    z_fraction = np.clip(
        (reference_coords[..., 2] - z_min) / max(z_max - z_min, 1.0),
        0.0,
        1.0,
    )
    stack_level = np.minimum((3.0 * z_fraction).astype(int), 2)
    angle = np.arctan2(dy, dx)
    angular_sector = np.minimum(
        (((angle + np.pi) / (2.0 * np.pi)) * 6.0).astype(int), 5
    )
    sector_id = stack_level * 6 + angular_sector + 1

    global_row: dict[str, float | int] = {
        "valid_myo_fraction": float(valid.sum() / max(myo_mask.sum(), 1)),
        "negative_jacobian_fraction": float(np.mean(det_f[myo_mask] <= 0.0)),
        "det_F_mean": float(np.mean(det_f[valid])) if np.any(valid) else float("nan"),
    }
    for name, value in components.items():
        global_row[name] = float(np.mean(value[valid]))
        global_row[f"{name}_std"] = float(np.std(value[valid]))

    regional_rows: list[dict] = []
    level_names = ("basal", "mid", "apical")
    for identifier in range(1, 19):
        sector_mask = valid & (sector_id == identifier)
        level = (identifier - 1) // 6
        row: dict[str, float | int | str] = {
            "sector_id": identifier,
            "level": level_names[level],
            "circumferential_sector": (identifier - 1) % 6 + 1,
            "n_voxels": int(sector_mask.sum()),
        }
        for name, value in components.items():
            row[name] = (
                float(np.mean(value[sector_mask]))
                if np.any(sector_mask)
                else float("nan")
            )
            row[f"{name}_std"] = (
                float(np.std(value[sector_mask]))
                if np.any(sector_mask)
                else float("nan")
            )
        regional_rows.append(row)
    return global_row, regional_rows


def _geometry_curves(labels: np.ndarray, spacing: np.ndarray) -> list[dict]:
    usable_slices = []
    for z_index in range(labels.shape[-1]):
        if all(
            np.any(frame[:, :, z_index] == LV_LABEL)
            and np.any(frame[:, :, z_index] == MYO_LABEL)
            for frame in labels
        ):
            usable_slices.append(z_index)
    if not usable_slices:
        raise RuntimeError("No short-axis slice contains LV and MYO in every frame")

    pixel_area = float(spacing[0] * spacing[1])
    measures = []
    for frame in labels:
        circumferences = []
        thicknesses = []
        for z_index in usable_slices:
            plane = frame[:, :, z_index]
            lv_area = float(np.sum(plane == LV_LABEL) * pixel_area)
            myo_area = float(np.sum(plane == MYO_LABEL) * pixel_area)
            endo_radius = np.sqrt(lv_area / np.pi)
            epi_radius = np.sqrt((lv_area + myo_area) / np.pi)
            circumferences.append(2.0 * np.pi * (endo_radius + epi_radius) / 2.0)
            thicknesses.append(epi_radius - endo_radius)
        measures.append((float(np.mean(circumferences)), float(np.mean(thicknesses))))

    c0, thickness0 = measures[0]
    rows = []
    for frame_index, (circumference, thickness) in enumerate(measures):
        rows.append(
            {
                "frame_index": frame_index,
                "GCS_geometry": (circumference - c0) / c0,
                "GRS_geometry": (thickness - thickness0) / thickness0,
                "n_common_slices": len(usable_slices),
            }
        )
    return rows


def _volume_curves(labels: np.ndarray, spacing: np.ndarray) -> list[dict]:
    voxel_volume_ml = float(np.prod(spacing) / 1000.0)
    rows = []
    for frame_index, frame in enumerate(labels):
        rows.append(
            {
                "frame_index": frame_index,
                "LV_volume_ml": float(np.sum(frame == LV_LABEL) * voxel_volume_ml),
                "MYO_volume_ml": float(np.sum(frame == MYO_LABEL) * voxel_volume_ml),
                "RV_volume_ml": float(np.sum(frame == 1) * voxel_volume_ml),
            }
        )
    return rows


def _configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "figure.dpi": 150,
            "savefig.dpi": 220,
        }
    )


def _plot_global(
    global_rows: list[dict],
    volume_rows: list[dict],
    es_frame: int,
    patient_id: str,
    output: Path,
) -> None:
    _configure_plot_style()
    cycle = np.asarray([row["cycle_percent"] for row in global_rows])
    figure, axes = plt.subplots(1, 3, figsize=(13.0, 4.2), constrained_layout=True)
    panels = [
        ("E_cc", "Circumferential strain", "#c53030"),
        ("E_rr", "Radial strain", "#2f855a"),
    ]
    for axis, (key, title, color) in zip(axes[:2], panels):
        values = np.asarray([row[key] for row in global_rows]) * 100.0
        axis.plot(cycle, values, color=color, linewidth=2.4)
        axis.axhline(0.0, color="black", linewidth=0.7)
        axis.axvline(100.0, color="#555555", linestyle="--")
        axis.scatter(
            [cycle[np.nanargmin(values)] if key != "E_rr" else cycle[np.nanargmax(values)]],
            [np.nanmin(values) if key != "E_rr" else np.nanmax(values)],
            color=color,
            s=28,
            zorder=3,
        )
        axis.set_title(title)
        axis.set_xlabel("Normalized ED-to-ES time (%)")
        axis.set_ylabel("Strain (%)")
        axis.text(
            98.0,
            axis.get_ylim()[1],
            "ES",
            va="top",
            ha="right",
            color="#555555",
        )

    axis = axes[2]
    frame_percent = np.linspace(0.0, 100.0, len(volume_rows))
    lv_volume = np.asarray([row["LV_volume_ml"] for row in volume_rows])
    axis.plot(frame_percent, lv_volume, color="#6b46c1", linewidth=2.4)
    axis.axvline(100.0, color="#555555", linestyle="--")
    axis.scatter([100.0], [lv_volume[-1]], color="#6b46c1", s=28)
    axis.set_title("LV cavity volume")
    axis.set_xlabel("Normalized ED-to-ES time (%)")
    axis.set_ylabel("Volume (mL)")

    figure.suptitle(f"{patient_id} - ED-to-ES short-axis deformation", fontsize=15)
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def _bullseye(
    axis: plt.Axes,
    values: dict[int, float],
    title: str,
    cmap: str,
    value_range: tuple[float, float],
    suffix: str,
) -> None:
    norm = colors.Normalize(vmin=value_range[0], vmax=value_range[1])
    colormap = plt.get_cmap(cmap)
    radii = ((2.0, 3.0), (1.0, 2.0), (0.15, 1.0))
    for level, (inner, outer) in enumerate(radii):
        for sector in range(6):
            identifier = level * 6 + sector + 1
            value = values.get(identifier, float("nan"))
            theta1 = sector * 60.0 - 180.0
            theta2 = theta1 + 60.0
            color = "#eeeeee" if not np.isfinite(value) else colormap(norm(value))
            axis.add_patch(
                Wedge(
                    (0, 0),
                    outer,
                    theta1,
                    theta2,
                    width=outer - inner,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=1.5,
                )
            )
            angle = np.deg2rad((theta1 + theta2) / 2.0)
            radius = (inner + outer) / 2.0
            text = "-" if not np.isfinite(value) else f"{value:.1f}{suffix}"
            axis.text(
                radius * np.cos(angle),
                radius * np.sin(angle),
                text,
                ha="center",
                va="center",
                fontsize=7.5,
                color="black",
            )
    axis.set_xlim(-3.15, 3.15)
    axis.set_ylim(-3.15, 3.15)
    axis.set_aspect("equal")
    axis.axis("off")
    axis.set_title(title, fontsize=11)
    scalar = plt.cm.ScalarMappable(norm=norm, cmap=colormap)
    plt.colorbar(scalar, ax=axis, fraction=0.045, pad=0.02)


def _plot_bullseye(
    regional_rows: list[dict], es_frame: int, patient_id: str, output: Path
) -> tuple[dict, list[dict]]:
    _configure_plot_style()
    systolic = [row for row in regional_rows if row["frame_index"] <= es_frame]
    summary = []
    peak_maps: dict[str, dict[int, float]] = {key: {} for key in ("E_rr", "E_cc")}
    ttp_map: dict[int, float] = {}
    for sector in range(1, 19):
        rows = [row for row in systolic if row["sector_id"] == sector]
        for key in ("E_rr", "E_cc"):
            values = np.asarray([row[key] for row in rows], dtype=float)
            peak_index = int(np.nanargmax(values) if key == "E_rr" else np.nanargmin(values))
            peak_maps[key][sector] = float(values[peak_index] * 100.0)
            summary.append(
                {
                    "sector_id": sector,
                    "component": key,
                    "peak_strain_percent": float(values[peak_index] * 100.0),
                    "peak_frame": int(rows[peak_index]["frame_index"]),
                    "peak_systolic_percent": float(
                        rows[peak_index]["frame_index"] / max(es_frame, 1) * 100.0
                    ),
                }
            )
        cc_values = np.asarray([row["E_cc"] for row in rows], dtype=float)
        ttp_map[sector] = float(rows[int(np.nanargmin(cc_values))]["frame_index"])

    figure, axes = plt.subplots(1, 3, figsize=(14.0, 4.8), constrained_layout=True)
    _bullseye(axes[0], peak_maps["E_rr"], "Peak radial strain", "YlOrRd", (0, 100), "%")
    _bullseye(axes[1], peak_maps["E_cc"], "Peak circumferential strain", "RdBu_r", (-30, 15), "%")
    _bullseye(
        axes[2],
        ttp_map,
        "Time to peak Ecc (frame)",
        "viridis",
        (0, es_frame),
        "",
    )
    figure.suptitle(f"{patient_id} - Short-axis 18-sector maps", fontsize=15)
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)
    return peak_maps, summary


def _plot_validation(
    global_rows: list[dict],
    geometry_rows: list[dict],
    es_frame: int,
    patient_id: str,
    output: Path,
) -> None:
    _configure_plot_style()
    x = np.linspace(0.0, 100.0, len(geometry_rows))
    geometry_cc = np.asarray([r["GCS_geometry"] for r in geometry_rows]) * 100
    geometry_rr = np.asarray([r["GRS_geometry"] for r in geometry_rows]) * 100
    motion_x = np.asarray([row["cycle_percent"] for row in global_rows])
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.0), constrained_layout=True)
    axes[0].plot(motion_x, np.asarray([r["E_cc"] for r in global_rows]) * 100, label="Motion tensor")
    axes[0].plot(x, geometry_cc, label="Label geometry")
    axes[0].set_title("Circumferential strain comparison")
    axes[0].set_ylabel("Strain (%)")
    axes[0].legend(frameon=False)

    axes[1].plot(motion_x, np.asarray([r["E_rr"] for r in global_rows]) * 100, label="Motion tensor")
    axes[1].plot(x, geometry_rr, label="Label geometry")
    axes[1].set_title("Radial strain comparison")
    axes[1].set_ylabel("Strain (%)")
    axes[1].legend(frameon=False)

    negative = np.asarray([r["negative_jacobian_fraction"] for r in global_rows]) * 100
    valid = np.asarray([r["valid_myo_fraction"] for r in global_rows]) * 100
    axes[2].plot(motion_x, valid, label="Valid myocardium")
    axes[2].plot(motion_x, negative, label="Negative Jacobian")
    axes[2].set_title("Deformation quality control")
    axes[2].set_ylabel("Voxels (%)")
    axes[2].set_ylim(bottom=0)
    axes[2].legend(frameon=False)
    for axis in axes:
        axis.axvline(100.0, color="#555555", linestyle="--")
        axis.set_xlabel("Normalized ED-to-ES time (%)")
    figure.suptitle(f"{patient_id} - ED-to-ES method agreement and QC", fontsize=15)
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def run(patient_dir: Path, output_dir: Path, smoothing_sigma: tuple[float, float, float]) -> dict:
    patient_id = patient_dir.name
    merged_dir = patient_dir / "results" / "bidirectional_merged" / patient_id
    label_path = merged_dir / "final_labels_sequence_sector_corrected.nii.gz"
    if not label_path.exists():
        label_path = merged_dir / "final_labels_sequence.nii.gz"
    sequence_path = patient_dir / "preprocessed" / f"{patient_id}_sequence.npz"
    sequence = np.load(sequence_path, allow_pickle=False)
    spacing = sequence["voxel_spacing"].astype(float)
    es_frame = int(sequence["es_frame_index0"])
    labels = nib.load(label_path).get_fdata().astype(np.int16)
    expected_shape = tuple(int(value) for value in sequence["sequence"].shape)
    if labels.shape != expected_shape:
        if labels.shape[:3] == expected_shape[1:] and labels.shape[-1] == expected_shape[0]:
            labels = np.moveaxis(labels, -1, 0)
        else:
            raise ValueError(f"Labels {labels.shape} do not match sequence {expected_shape}")

    output_dir.mkdir(parents=True, exist_ok=True)
    fields = _load_systolic_backward_fields(
        patient_dir, tuple(labels.shape[1:]), es_frame
    )
    systolic_labels = labels[: es_frame + 1]
    centroids = _lv_centroids_per_slice(labels[0])

    global_rows: list[dict] = []
    regional_rows: list[dict] = []
    for frame_index, field in enumerate(fields):
        global_row, frame_regions = _strain_from_backward_field(
            field,
            labels[frame_index],
            labels[0],
            spacing,
            centroids,
            smoothing_sigma,
        )
        global_rows.append(
            {
                "cycle_position": frame_index,
                "frame_index": frame_index,
                "cycle_percent": frame_index / max(es_frame, 1) * 100.0,
                **global_row,
            }
        )
        regional_rows.extend(
            {"frame_index": frame_index, **row} for row in frame_regions
        )

    geometry_rows = _geometry_curves(systolic_labels, spacing)
    volume_rows = _volume_curves(systolic_labels, spacing)
    _write_csv(output_dir / "global_strain_ed_to_es.csv", global_rows)
    (output_dir / "global_strain_full_cycle.csv").unlink(missing_ok=True)
    _write_csv(output_dir / "regional_strain_18_segments.csv", regional_rows)
    _write_csv(output_dir / "geometry_strain_validation.csv", geometry_rows)
    _write_csv(output_dir / "cardiac_volumes.csv", volume_rows)

    _plot_global(
        global_rows,
        volume_rows,
        es_frame,
        patient_id,
        output_dir / "figure_1_global_strain_curves.png",
    )
    _, peak_rows = _plot_bullseye(
        regional_rows,
        es_frame,
        patient_id,
        output_dir / "figure_2_segmental_bullseye.png",
    )
    _write_csv(output_dir / "segmental_peak_strain.csv", peak_rows)
    _plot_validation(
        global_rows,
        geometry_rows,
        es_frame,
        patient_id,
        output_dir / "figure_3_method_validation_qc.png",
    )

    systolic = global_rows
    peak_rr = max(systolic, key=lambda row: row["E_rr"])
    peak_cc = min(systolic, key=lambda row: row["E_cc"])
    lv_edv = volume_rows[0]["LV_volume_ml"]
    lv_esv = volume_rows[es_frame]["LV_volume_ml"]
    ejection_fraction = (lv_edv - lv_esv) / lv_edv * 100.0
    cc_peak_frames = [
        row["peak_frame"]
        for row in peak_rows
        if row["component"] == "E_cc"
    ]
    mechanical_dispersion_frames = float(np.std(cc_peak_frames, ddof=0))
    cc_peak_systolic_percent = [
        row["peak_systolic_percent"]
        for row in peak_rows
        if row["component"] == "E_cc"
    ]
    mechanical_dispersion_systolic_percent = float(
        np.std(cc_peak_systolic_percent, ddof=0)
    )
    systolic_geometry = geometry_rows
    peak_geometry_gcs = min(row["GCS_geometry"] for row in systolic_geometry)
    peak_geometry_grs = max(row["GRS_geometry"] for row in systolic_geometry)
    summary = {
        "patient_id": patient_id,
        "label_path": str(label_path.resolve()),
        "input_frames": int(labels.shape[0]),
        "analyzed_frames": int(len(global_rows)),
        "ed_frame": 0,
        "es_frame": es_frame,
        "voxel_spacing_mm": spacing.tolist(),
        "peak_GRS_percent": float(peak_rr["E_rr"] * 100.0),
        "peak_GRS_frame": int(peak_rr["frame_index"]),
        "peak_GCS_percent": float(peak_cc["E_cc"] * 100.0),
        "peak_GCS_frame": int(peak_cc["frame_index"]),
        "LV_EDV_ml": lv_edv,
        "LV_ESV_ml": lv_esv,
        "LVEF_percent": ejection_fraction,
        "mechanical_dispersion_Ecc_frames": mechanical_dispersion_frames,
        "mechanical_dispersion_Ecc_systolic_percent": (
            mechanical_dispersion_systolic_percent
        ),
        "peak_geometry_GCS_percent": float(peak_geometry_gcs * 100.0),
        "peak_geometry_GRS_percent": float(peak_geometry_grs * 100.0),
        "ES_valid_myo_fraction": float(global_rows[es_frame]["valid_myo_fraction"]),
        "ES_negative_jacobian_fraction": float(
            global_rows[es_frame]["negative_jacobian_fraction"]
        ),
        "method_note": (
            "Exploratory ED-to-ES short-axis Green-Lagrange radial and "
            "circumferential strain using the NODEO small-displacement "
            "conversion u_forward ~= -u_backward. Frames after ES and all "
            "long-axis strain metrics are excluded."
        ),
    }
    (output_dir / "strain_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    report = f"""# {patient_id} myocardial strain analysis

## Main results

- Analysis interval: ED frame 0 through ES frame {es_frame} ({len(global_rows)} frames); voxel spacing: {spacing[0]:.1f} x {spacing[1]:.1f} x {spacing[2]:.1f} mm.
- Motion-derived peak GRS: {summary['peak_GRS_percent']:.2f}% at frame {summary['peak_GRS_frame']}.
- Motion-derived peak GCS: {summary['peak_GCS_percent']:.2f}% at frame {summary['peak_GCS_frame']}.
- LV EDV / ESV: {lv_edv:.2f} / {lv_esv:.2f} mL; segmentation-derived LVEF: {ejection_fraction:.2f}%.
- Circumferential mechanical dispersion: {mechanical_dispersion_frames:.2f} frames.
- Normalized circumferential mechanical dispersion: {mechanical_dispersion_systolic_percent:.2f}% of the ED-to-ES interval.

## Quality control

- Valid myocardium at ES: {summary['ES_valid_myo_fraction'] * 100.0:.2f}%.
- Negative-Jacobian myocardium at ES: {summary['ES_negative_jacobian_fraction'] * 100.0:.2f}%.
- Geometry-derived systolic peaks: GRS {summary['peak_geometry_GRS_percent']:.2f}%, GCS {summary['peak_geometry_GCS_percent']:.2f}%.

## Interpretation constraint

These are exploratory ED-to-ES short-axis Green-Lagrange strain estimates. Frames after ES, longitudinal strain, and GLS are not calculated. The sizable motion-vs-geometry disagreement means the values should not be interpreted as clinical measurements without registration refinement and independent validation.
"""
    (output_dir / "analysis_report.md").write_text(report, encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--smoothing-sigma",
        type=float,
        nargs=3,
        default=(1.0, 1.0, 0.35),
        metavar=("X", "Y", "Z"),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    patient_dir = args.patient_dir.resolve()
    output_dir = args.output_dir or patient_dir / "mechanics" / "paper_style_strain"
    summary = run(patient_dir, output_dir.resolve(), tuple(args.smoothing_sigma))
    print(json.dumps(summary, indent=2))
    print(f"Outputs: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
