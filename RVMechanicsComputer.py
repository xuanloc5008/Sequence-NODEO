"""RV regional mechanics from PointODE material-point trajectories.

Computes per-region, per-frame mechanics quantities for the right ventricle:
    * inward displacement (mm) — motion toward the RV centroid at ED
    * surface strain — fractional change in local point-neighbourhood area
    * area change (mm²) — absolute area change in local neighbourhood
    * peak contraction frame
    * instantaneous velocity (mm / frame)

All values are confidence-weighted averages per region.

Coordinate convention
---------------------
States in ``pointcloud_trajectory.npz`` are normalised [-1,1] coordinates.
We convert to physical mm using voxel_spacing before any distance computation.

Output
------
``rv_regional_mechanics.csv`` with columns:
    frame_index, region_id, region_name,
    inward_disp_mm, inward_disp_std,
    surface_strain, surface_strain_std,
    area_change_mm2, area_change_std,
    velocity_mm_frame, velocity_std,
    confidence_mean, confidence_std, n_points
"""

from __future__ import annotations

import csv
import os

import numpy as np

from CardiacRegionLabeling import RV_REGION_NAMES, RV_APEX_ID, RV_MID_ID, RV_INFLOW_ID, RV_OUTFLOW_ID, region_name


RV_LABEL = 1
ALL_RV_REGION_IDS = (RV_APEX_ID, RV_MID_ID, RV_INFLOW_ID, RV_OUTFLOW_ID)


def _normalised_to_mm(
        states: np.ndarray,
        spatial_shape: tuple[int, ...],
        voxel_spacing: np.ndarray) -> np.ndarray:
    """Convert normalised [-1,1]³ trajectory to physical mm coordinates.

    Returns array of same shape as states.
    """
    shape = np.asarray(spatial_shape, dtype=np.float64)
    spacing = np.asarray(voxel_spacing, dtype=np.float64)
    # voxel_coord = (state + 1) / 2 * (shape - 1)
    # mm_coord = voxel_coord * spacing
    vox = (np.asarray(states, dtype=np.float64) + 1.0) / 2.0 * (shape - 1)
    return (vox * spacing).astype(np.float32)


def _rv_centroid_ed(states_mm: np.ndarray, rv_mask: np.ndarray) -> np.ndarray:
    """Compute RV centroid at ED (frame 0) in mm."""
    if not np.any(rv_mask):
        return np.zeros(3, dtype=np.float64)
    return states_mm[0, rv_mask].mean(axis=0).astype(np.float64)


def _inward_normal(pts_ed: np.ndarray, centroid: np.ndarray) -> np.ndarray:
    """Unit inward normal per point: direction from point to centroid at ED.

    Returns
    -------
    normals : (M, 3) unit vectors pointing toward centroid.
    """
    delta = centroid[None, :] - pts_ed  # (M, 3)
    norms = np.linalg.norm(delta, axis=1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    return (delta / norms).astype(np.float32)


def _local_area_at_frame(
        pts: np.ndarray,
        k_neighbours: int = 6) -> np.ndarray:
    """Estimate local "surface area" per point as the mean squared distance
    to its k nearest neighbours (proxy for local neighbourhood volume).

    Returns
    -------
    local_area : (M,) float32 — local area proxy, comparable across frames.
    """
    if pts.shape[0] < 2:
        return np.ones(pts.shape[0], dtype=np.float32)
    k = min(k_neighbours, pts.shape[0] - 1)
    # Pairwise squared distances — O(M²) but M is typically small per region
    diff = pts[:, None, :] - pts[None, :, :]  # (M, M, 3)
    sq_dist = np.sum(diff ** 2, axis=2)        # (M, M)
    np.fill_diagonal(sq_dist, np.inf)
    knn_dist = np.partition(sq_dist, k - 1, axis=1)[:, :k]  # (M, k)
    return np.mean(knn_dist, axis=1).astype(np.float32)


def compute_rv_region_mechanics(
        states: np.ndarray,
        region_id: np.ndarray,
        source_labels: np.ndarray,
        point_confidence: np.ndarray,
        spatial_shape: tuple[int, ...],
        voxel_spacing: np.ndarray,
        frame_indices: np.ndarray | None = None) -> list[dict]:
    """Compute per-frame, per-RV-region mechanics quantities.

    Parameters
    ----------
    states:
        Normalised trajectory (T, N, 3).
    region_id:
        Region IDs fixed at ED (N,).
    source_labels:
        Label at ED for each point (N,).
    point_confidence:
        Confidence per point per frame (T, N).
    spatial_shape, voxel_spacing:
        For coordinate conversion.
    frame_indices:
        Original cardiac frame indices (T,). Defaults to 0..T-1.

    Returns
    -------
    List of dicts, one per (frame, region) combination.
    """
    T, N, _ = states.shape
    states_mm = _normalised_to_mm(states, spatial_shape, voxel_spacing)  # (T,N,3)
    if frame_indices is None:
        frame_indices = np.arange(T, dtype=np.int32)

    rv_mask = source_labels == RV_LABEL
    centroid_ed = _rv_centroid_ed(states_mm, rv_mask)

    # Inward normals for each RV point (fixed at ED)
    rv_pts_ed = states_mm[0, rv_mask]               # (M_rv, 3)
    inward_normals = _inward_normal(rv_pts_ed, centroid_ed)  # (M_rv, 3)

    # ED local area per RV point
    local_area_ed_per_region: dict[int, np.ndarray] = {}
    rv_indices_global = np.where(rv_mask)[0]

    rows: list[dict] = []

    for t in range(T):
        displacement_mm = states_mm[t] - states_mm[0]  # (N, 3)

        for reg_id in ALL_RV_REGION_IDS:
            pts_mask_local = (region_id[rv_mask] == reg_id)  # (M_rv,)
            if not np.any(pts_mask_local):
                continue
            # Global indices for this region's points
            global_idx = rv_indices_global[pts_mask_local]
            conf = point_confidence[t, global_idx]                   # (M,)
            conf_w = np.clip(conf, 1e-6, 1.0)

            pts_t_mm = states_mm[t, global_idx]                     # (M, 3)
            pts_0_mm = states_mm[0, global_idx]                     # (M, 3)
            norms = inward_normals[pts_mask_local]                   # (M, 3)
            disp = displacement_mm[global_idx]                      # (M, 3)

            # Inward displacement: project onto inward normal
            inward = np.sum(disp * norms, axis=1)                   # (M,)
            inward_w_mean = float(np.average(inward, weights=conf_w))
            inward_w_std = float(np.sqrt(np.average(
                (inward - inward_w_mean) ** 2, weights=conf_w)))

            # Velocity: ||pos[t] - pos[t-1]|| in mm
            if t > 0:
                pts_prev = states_mm[t - 1, global_idx]
                vel = np.linalg.norm(pts_t_mm - pts_prev, axis=1)   # (M,)
            else:
                vel = np.zeros(pts_t_mm.shape[0], dtype=np.float32)
            vel_w_mean = float(np.average(vel, weights=conf_w))
            vel_w_std = float(np.sqrt(np.average(
                (vel - vel_w_mean) ** 2, weights=conf_w)))

            # Surface area proxy
            area_t = _local_area_at_frame(pts_t_mm)                 # (M,)
            if reg_id not in local_area_ed_per_region or t == 0:
                local_area_ed_per_region[reg_id] = _local_area_at_frame(pts_0_mm)
            area_ed = local_area_ed_per_region[reg_id]              # (M,)
            area_change = area_t - area_ed                          # (M,)
            surf_strain = area_change / np.where(area_ed < 1e-8, 1.0, area_ed)
            surf_strain_w = float(np.average(surf_strain, weights=conf_w))
            surf_strain_std = float(np.sqrt(np.average(
                (surf_strain - surf_strain_w) ** 2, weights=conf_w)))
            area_change_w = float(np.average(area_change, weights=conf_w))
            area_change_std = float(np.sqrt(np.average(
                (area_change - area_change_w) ** 2, weights=conf_w)))

            rows.append({
                "frame_index": int(frame_indices[t]),
                "region_id": int(reg_id),
                "region_name": region_name(reg_id),
                "inward_disp_mm": inward_w_mean,
                "inward_disp_std": inward_w_std,
                "surface_strain": surf_strain_w,
                "surface_strain_std": surf_strain_std,
                "area_change_mm2": area_change_w,
                "area_change_std": area_change_std,
                "velocity_mm_frame": vel_w_mean,
                "velocity_std": vel_w_std,
                "confidence_mean": float(np.mean(conf_w)),
                "confidence_std": float(np.std(conf_w)),
                "n_points": int(np.sum(pts_mask_local)),
            })

    return rows


def save_rv_mechanics(output_dir: str, rows: list[dict]) -> str:
    """Save ``rv_regional_mechanics.csv``."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "rv_regional_mechanics.csv")
    fieldnames = [
        "frame_index", "region_id", "region_name",
        "inward_disp_mm", "inward_disp_std",
        "surface_strain", "surface_strain_std",
        "area_change_mm2", "area_change_std",
        "velocity_mm_frame", "velocity_std",
        "confidence_mean", "confidence_std", "n_points",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path
