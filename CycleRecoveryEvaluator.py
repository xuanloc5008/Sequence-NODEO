"""Evaluate end-of-cycle recovery quality.

Compares the last frame of the cardiac cycle (ED_end) to the first frame (ED_start)
to measure how well the registration closed the cycle.

Metrics
-------
* point_cloud_closure_error_mm : mean ‖p(T-1) − p(0)‖ over all material points
* residual_strain_E_cc : mean |E_cc(T-1)| over MYO voxels
* residual_strain_E_rr : mean |E_rr(T-1)| over MYO voxels
* residual_strain_E_ll : mean |E_ll(T-1)| over MYO voxels
* label_dice_rv / _myo / _lv : Dice(label[0], label[T-1]) per structure
* mean_surface_distance_rv / _myo / _lv : MCD in mm
* rv_volume_recovery : Vol_RV(T-1) / Vol_RV(0)
* myo_volume_recovery : Vol_MYO(T-1) / Vol_MYO(0)
* lv_volume_recovery : Vol_LV(T-1) / Vol_LV(0)
* det_F_negative_frac_last : fraction of voxels with det(F) ≤ 0 at last frame

Output: ``cycle_recovery_metrics.csv`` (single-row CSV)
"""

from __future__ import annotations

import csv
import os

import numpy as np
from scipy import ndimage


RV_LABEL = 1
MYO_LABEL = 2
LV_LABEL = 3


# ──────────────────────────────────────────────────────────────────────────────
# Label overlap metrics (re-implemented locally to avoid import cycle)
# ──────────────────────────────────────────────────────────────────────────────

def _dice(a: np.ndarray, b: np.ndarray, label: int) -> float:
    """Dice coefficient for a single label."""
    ma = a == label
    mb = b == label
    denom = float(ma.sum() + mb.sum())
    if denom < 1:
        return float("nan")
    return float(2.0 * np.logical_and(ma, mb).sum() / denom)


def _mean_contour_distance_mm(
        a: np.ndarray, b: np.ndarray, label: int, voxel_spacing: np.ndarray) -> float:
    """Mean symmetric contour distance in mm for a single label."""
    ma = (a == label).astype(np.uint8)
    mb = (b == label).astype(np.uint8)
    if not ma.any() or not mb.any():
        return float("nan")
    # Surface voxels = voxels adjacent to background
    def _surface(m):
        eroded = ndimage.binary_erosion(m)
        return m.astype(bool) & ~eroded

    sa = _surface(ma)
    sb = _surface(mb)
    if not sa.any() or not sb.any():
        return 0.0
    da = ndimage.distance_transform_edt(~sa, sampling=voxel_spacing)
    db = ndimage.distance_transform_edt(~sb, sampling=voxel_spacing)
    mcd_a_to_b = float(da[sb].mean()) if sb.any() else 0.0
    mcd_b_to_a = float(db[sa].mean()) if sa.any() else 0.0
    return float((mcd_a_to_b + mcd_b_to_a) / 2.0)


def _volume_mm3(label_vol: np.ndarray, label: int, voxel_spacing: np.ndarray) -> float:
    voxel_vol = float(np.prod(voxel_spacing))
    return float((label_vol == label).sum()) * voxel_vol


# ──────────────────────────────────────────────────────────────────────────────
# Point-cloud closure
# ──────────────────────────────────────────────────────────────────────────────

def _point_cloud_closure_mm(
        states: np.ndarray,
        spatial_shape: tuple[int, ...],
        voxel_spacing: np.ndarray) -> float:
    """Mean ‖p(T-1) − p(0)‖ in mm."""
    shape = np.asarray(spatial_shape, dtype=np.float64)
    spacing = np.asarray(voxel_spacing, dtype=np.float64)

    def _to_mm(pts_norm):
        vox = (np.asarray(pts_norm, dtype=np.float64) + 1.0) / 2.0 * (shape - 1)
        return vox * spacing

    p0 = _to_mm(states[0])    # (N, 3)
    p_last = _to_mm(states[-1])
    dist = np.linalg.norm(p_last - p0, axis=1)
    return float(np.mean(dist))


# ──────────────────────────────────────────────────────────────────────────────
# Residual strain (from last displacement field)
# ──────────────────────────────────────────────────────────────────────────────

def _residual_strain_metrics(
        last_displacement_field: np.ndarray,
        label_last: np.ndarray,
        voxel_spacing: np.ndarray) -> dict:
    """Mean |E| over MYO voxels at the last frame."""
    from MyoStrainComputer import _deformation_gradient, _green_lagrange

    u_fwd = -last_displacement_field * voxel_spacing[None, None, None, :]
    F = _deformation_gradient(u_fwd, voxel_spacing)
    E = _green_lagrange(F)
    det_F = np.linalg.det(F)

    myo = label_last == MYO_LABEL
    if not np.any(myo):
        return {
            "residual_strain_E_cc": float("nan"),
            "residual_strain_E_rr": float("nan"),
            "residual_strain_E_ll": float("nan"),
            "det_F_negative_frac_last": float("nan"),
        }
    from MyoStrainComputer import _lv_centroid_3d, _cardiac_frame, _project_strain
    centroid = _lv_centroid_3d(label_last)
    myo_coords = np.argwhere(myo)
    e_r, e_c, e_l = _cardiac_frame(myo_coords, centroid, voxel_spacing)
    E_myo = E[myo_coords[:, 0], myo_coords[:, 1], myo_coords[:, 2]]
    det_myo = det_F[myo_coords[:, 0], myo_coords[:, 1], myo_coords[:, 2]]
    E_rr, E_cc, E_ll, _ = _project_strain(E_myo, e_r, e_c, e_l)
    return {
        "residual_strain_E_cc": float(np.mean(np.abs(E_cc))),
        "residual_strain_E_rr": float(np.mean(np.abs(E_rr))),
        "residual_strain_E_ll": float(np.mean(np.abs(E_ll))),
        "det_F_negative_frac_last": float(np.mean(det_myo <= 0)),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Main evaluation function
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_cycle_recovery(
        states: np.ndarray,
        labels_4d: np.ndarray,
        spatial_shape: tuple[int, ...],
        voxel_spacing: np.ndarray,
        last_displacement_field: np.ndarray | None = None) -> dict:
    """Compute all cycle-recovery metrics.

    Parameters
    ----------
    states : (T, N, 3) normalised point trajectory.
    labels_4d : (T, X, Y, Z) label sequence.
    spatial_shape : (X, Y, Z).
    voxel_spacing : (3,) mm per voxel.
    last_displacement_field : (X, Y, Z, 3) backward field at last frame,
        or None to skip residual strain computation.

    Returns
    -------
    Single dict of all cycle-recovery metrics.
    """
    voxel_spacing = np.asarray(voxel_spacing, dtype=np.float64)
    label_ed = labels_4d[0]
    label_last = labels_4d[-1]

    metrics: dict = {}

    # Point-cloud closure
    metrics["point_cloud_closure_error_mm"] = _point_cloud_closure_mm(
        states, spatial_shape, voxel_spacing
    )

    # Label overlap
    for lbl, name in [(RV_LABEL, "rv"), (MYO_LABEL, "myo"), (LV_LABEL, "lv")]:
        metrics["label_dice_%s" % name] = _dice(label_ed, label_last, lbl)
        metrics["mean_surface_distance_%s_mm" % name] = _mean_contour_distance_mm(
            label_ed, label_last, lbl, voxel_spacing
        )
        vol_ed = _volume_mm3(label_ed, lbl, voxel_spacing)
        vol_last = _volume_mm3(label_last, lbl, voxel_spacing)
        metrics["%s_volume_ed_mm3" % name] = vol_ed
        metrics["%s_volume_last_mm3" % name] = vol_last
        metrics["%s_volume_recovery" % name] = (
            vol_last / vol_ed if vol_ed > 0 else float("nan")
        )

    # Residual strain
    if last_displacement_field is not None:
        strain_metrics = _residual_strain_metrics(
            last_displacement_field, label_last, voxel_spacing
        )
        metrics.update(strain_metrics)
    else:
        metrics.update({
            "residual_strain_E_cc": float("nan"),
            "residual_strain_E_rr": float("nan"),
            "residual_strain_E_ll": float("nan"),
            "det_F_negative_frac_last": float("nan"),
        })

    return metrics


def save_cycle_recovery(output_dir: str, metrics: dict) -> str:
    """Save ``cycle_recovery_metrics.csv``."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "cycle_recovery_metrics.csv")
    fieldnames = [
        "point_cloud_closure_error_mm",
        "label_dice_rv", "label_dice_myo", "label_dice_lv",
        "mean_surface_distance_rv_mm",
        "mean_surface_distance_myo_mm",
        "mean_surface_distance_lv_mm",
        "rv_volume_ed_mm3", "rv_volume_last_mm3", "rv_volume_recovery",
        "myo_volume_ed_mm3", "myo_volume_last_mm3", "myo_volume_recovery",
        "lv_volume_ed_mm3", "lv_volume_last_mm3", "lv_volume_recovery",
        "residual_strain_E_cc", "residual_strain_E_rr", "residual_strain_E_ll",
        "det_F_negative_frac_last",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerow(metrics)
    return path
