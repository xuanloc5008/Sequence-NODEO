"""Assign region IDs to material points at the ED frame.

Region IDs are determined once at ED and then carried unchanged through the
entire cardiac cycle.  This preserves Lagrangian identity across all frames.

MYO regions
-----------
The myocardium is divided into angular sectors around the LV centroid in each
short-axis slice, then grouped into base/mid/apex levels along the long axis.
The default is 6 circumferential sectors × 3 longitudinal levels = 18 regions.

RV regions
----------
The RV cavity is divided into 4 anatomical regions based on the long-axis
position (z percentile) relative to the RV extent:
    * apex      — bottom 20 % of RV z-extent
    * mid       — middle 40 %
    * inflow    — upper 20 % (posterior/inferior wall)
    * outflow   — top 20 % (anterior/superior, RVOT direction)

Region ID encoding (int16)
--------------------------
    0     — unassigned (background or outside any structure)
    1–N   — MYO sectors  (n_circ_sectors × n_long_levels)
    101   — RV apex
    102   — RV mid
    103   — RV inflow
    104   — RV outflow

Structure IDs
-------------
    1 = RV, 2 = MYO, 3 = LV  (matching SectorCorrectNODEOLabels constants)
"""

from __future__ import annotations

import csv
import os

import numpy as np
from scipy import ndimage


RV_LABEL = 1
MYO_LABEL = 2
LV_LABEL = 3

# RV region IDs
RV_APEX_ID = 101
RV_MID_ID = 102
RV_INFLOW_ID = 103
RV_OUTFLOW_ID = 104

RV_REGION_NAMES = {
    RV_APEX_ID: "rv_apex",
    RV_MID_ID: "rv_mid",
    RV_INFLOW_ID: "rv_inflow",
    RV_OUTFLOW_ID: "rv_outflow",
}


def _lv_centroid_per_slice(label_ed: np.ndarray) -> np.ndarray:
    """Return LV centroid (x, y) for each axial slice z.

    Falls back to MYO centroid if LV is empty in that slice.

    Returns
    -------
    centroids : (Z, 2) float array — (x, y) per slice; NaN where both empty.
    """
    Z = label_ed.shape[2]
    centroids = np.full((Z, 2), np.nan, dtype=np.float64)
    for z in range(Z):
        sl = label_ed[:, :, z]
        lv = sl == LV_LABEL
        myo = sl == MYO_LABEL
        if np.any(lv):
            cy, cx = ndimage.center_of_mass(lv)
        elif np.any(myo):
            cy, cx = ndimage.center_of_mass(myo)
        else:
            continue
        centroids[z] = [cx, cy]
    return centroids


def _angular_sector(dx: np.ndarray, dy: np.ndarray, n_sectors: int) -> np.ndarray:
    """Map displacement vectors (dx, dy) to sector indices 0..n_sectors-1."""
    angle = np.arctan2(dy, dx)  # [-π, π]
    sector = ((angle + np.pi) / (2 * np.pi) * n_sectors).astype(np.int32)
    return np.clip(sector, 0, n_sectors - 1)


def _myo_longitudinal_level(z: int, z_min: int, z_max: int, n_levels: int) -> int:
    """Map z slice index to longitudinal level 0..n_levels-1 (apex→base)."""
    z_range = max(z_max - z_min, 1)
    level = int((z - z_min) / z_range * n_levels)
    return min(level, n_levels - 1)


def assign_myo_regions(
        label_ed: np.ndarray,
        points_ed_voxel: np.ndarray,
        source_labels: np.ndarray,
        n_circ_sectors: int = 6,
        n_long_levels: int = 3) -> np.ndarray:
    """Assign circumferential×longitudinal sector IDs to MYO points.

    Parameters
    ----------
    label_ed:
        ED label volume (X, Y, Z), values 0/1/2/3.
    points_ed_voxel:
        Material point voxel coordinates at ED, shape (N, 3) = (x, y, z).
    source_labels:
        Label of each point at ED, shape (N,).
    n_circ_sectors:
        Number of circumferential angular sectors.
    n_long_levels:
        Number of longitudinal (apex→base) levels.

    Returns
    -------
    region_id : int16 array (N,) — sector ID for MYO points, 0 elsewhere.
        MYO sector IDs run from 1 to n_circ_sectors * n_long_levels.
    """
    N = points_ed_voxel.shape[0]
    region_id = np.zeros(N, dtype=np.int16)
    myo_mask_global = label_ed == MYO_LABEL
    if not np.any(myo_mask_global):
        return region_id

    # Longitudinal extent of MYO
    z_coords = np.argwhere(myo_mask_global)[:, 2]
    z_min, z_max = int(z_coords.min()), int(z_coords.max())

    centroids = _lv_centroid_per_slice(label_ed)  # (Z, 2) cx, cy

    myo_pts_mask = source_labels == MYO_LABEL
    if not np.any(myo_pts_mask):
        return region_id

    pts = points_ed_voxel[myo_pts_mask]  # (M, 3)  x, y, z
    x_pts = pts[:, 0]
    y_pts = pts[:, 1]
    z_pts = pts[:, 2].astype(np.int32)
    z_pts_clipped = np.clip(z_pts, 0, label_ed.shape[2] - 1)

    # Get centroid for each point's slice
    cx = centroids[z_pts_clipped, 0]
    cy = centroids[z_pts_clipped, 1]
    # Use global centroid where per-slice centroid is NaN
    global_cx = np.nanmean(centroids[:, 0])
    global_cy = np.nanmean(centroids[:, 1])
    nan_mask = np.isnan(cx)
    cx[nan_mask] = global_cx
    cy[nan_mask] = global_cy

    dx = x_pts - cx
    dy = y_pts - cy

    circ = _angular_sector(dx, dy, n_circ_sectors)  # (M,) 0-based
    long_lvl = np.array([
        _myo_longitudinal_level(int(z), z_min, z_max, n_long_levels)
        for z in z_pts_clipped
    ], dtype=np.int32)

    # Encode: sector_id = long_lvl * n_circ_sectors + circ + 1  (1-indexed)
    sector_id = (long_lvl * n_circ_sectors + circ + 1).astype(np.int16)
    region_id[myo_pts_mask] = sector_id
    return region_id


def assign_rv_regions(
        label_ed: np.ndarray,
        points_ed_voxel: np.ndarray,
        source_labels: np.ndarray) -> np.ndarray:
    """Assign anatomical region IDs (apex/mid/inflow/outflow) to RV points.

    Regions are defined by z-percentile thresholds of the RV extent:
        apex    : bottom 20 %
        mid     : 20–60 %
        inflow  : 60–80 %
        outflow : top 20 %

    Parameters
    ----------
    label_ed:
        ED label volume (X, Y, Z).
    points_ed_voxel:
        Point voxel coordinates at ED, shape (N, 3).
    source_labels:
        Label of each point at ED, shape (N,).

    Returns
    -------
    region_id : int16 array (N,) with RV_*_ID values for RV points, 0 elsewhere.
    """
    N = points_ed_voxel.shape[0]
    region_id = np.zeros(N, dtype=np.int16)
    rv_mask_global = label_ed == RV_LABEL
    if not np.any(rv_mask_global):
        return region_id

    rv_z = np.argwhere(rv_mask_global)[:, 2]
    z_min, z_max = float(rv_z.min()), float(rv_z.max())
    z_range = max(z_max - z_min, 1.0)

    # z-percentile thresholds
    apex_thresh = z_min + 0.20 * z_range
    mid_thresh = z_min + 0.60 * z_range
    inflow_thresh = z_min + 0.80 * z_range

    rv_pts_mask = source_labels == RV_LABEL
    if not np.any(rv_pts_mask):
        return region_id

    pts_z = points_ed_voxel[rv_pts_mask, 2]

    ids = np.full(int(np.sum(rv_pts_mask)), RV_MID_ID, dtype=np.int16)
    ids[pts_z <= apex_thresh] = RV_APEX_ID
    ids[(pts_z > mid_thresh) & (pts_z <= inflow_thresh)] = RV_INFLOW_ID
    ids[pts_z > inflow_thresh] = RV_OUTFLOW_ID

    region_id[rv_pts_mask] = ids
    return region_id


def label_regions(
        label_ed: np.ndarray,
        states: np.ndarray,
        source_labels: np.ndarray,
        spatial_shape: tuple[int, ...],
        n_circ_sectors: int = 6,
        n_long_levels: int = 3) -> dict:
    """Full region labeling pipeline.

    Computes MYO sector IDs and RV anatomical region IDs from the ED frame
    and returns a combined ``region_id`` array that is held constant for the
    full cardiac cycle.

    Parameters
    ----------
    label_ed:
        ED label volume (X, Y, Z).
    states:
        Point trajectory (T, N, 3), normalised coordinates.
    source_labels:
        Label of each point at ED (N,), values 0/1/2/3.
    spatial_shape:
        (X, Y, Z) voxel dimensions.
    n_circ_sectors, n_long_levels:
        Sector decomposition parameters.

    Returns
    -------
    dict with:
        ``region_id``     : int16 (N,) combined region IDs
        ``structure_id``  : int16 (N,) anatomical structure (1=RV, 2=MYO, 3=LV)
        ``myo_region_id`` : int16 (N,)
        ``rv_region_id``  : int16 (N,)
    """
    from MaterialPointAssignment import normalized_to_voxel

    N = states.shape[1]
    pts_ed_vox = normalized_to_voxel(states[0], spatial_shape)  # (N, 3)

    myo_regions = assign_myo_regions(
        label_ed, pts_ed_vox, source_labels,
        n_circ_sectors=n_circ_sectors, n_long_levels=n_long_levels,
    )
    rv_regions = assign_rv_regions(label_ed, pts_ed_vox, source_labels)

    combined = np.zeros(N, dtype=np.int16)
    combined[myo_regions > 0] = myo_regions[myo_regions > 0]
    combined[rv_regions > 0] = rv_regions[rv_regions > 0]

    return {
        "region_id": combined,
        "structure_id": source_labels.astype(np.int16),
        "myo_region_id": myo_regions,
        "rv_region_id": rv_regions,
    }


def region_name(region_id: int, n_circ_sectors: int = 6, n_long_levels: int = 3) -> str:
    """Human-readable name for a region ID."""
    if region_id == 0:
        return "unassigned"
    if region_id in RV_REGION_NAMES:
        return RV_REGION_NAMES[region_id]
    # MYO sector
    idx = region_id - 1  # 0-based
    long_lvl = idx // n_circ_sectors
    circ = idx % n_circ_sectors
    level_names = ["apex", "mid", "base"]
    level_str = level_names[long_lvl] if long_lvl < len(level_names) else "l%d" % long_lvl
    return "myo_%s_s%d" % (level_str, circ + 1)


def save_point_region_assignments(
        output_dir: str,
        region_result: dict,
        n_circ_sectors: int = 6,
        n_long_levels: int = 3) -> str:
    """Save ``point_region_assignments.csv``."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "point_region_assignments.csv")
    N = len(region_result["region_id"])
    fieldnames = ["point_id", "structure_id", "region_id", "region_name"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(N):
            rid = int(region_result["region_id"][i])
            writer.writerow({
                "point_id": i,
                "structure_id": int(region_result["structure_id"][i]),
                "region_id": rid,
                "region_name": region_name(rid, n_circ_sectors, n_long_levels),
            })
    return path
