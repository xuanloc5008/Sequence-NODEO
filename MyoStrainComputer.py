"""Myocardial strain computation from dense displacement / deformation fields.

Theory
------
Given the displacement field u(x) (backward field: maps target voxels to
source voxels, so u = φ^{-1}(x) - x), the Lagrangian deformation gradient is:

    F = I + ∇u

where ∇u is computed via finite differences on the displacement volume.

The Green–Lagrange strain tensor is:

    E = ½ (Fᵀ F − I)

This tensor is then projected onto the cardiac coordinate frame (radial,
circumferential, longitudinal) to extract clinically relevant strain components.

Deformation field convention
-----------------------------
``df_t*.nii.gz`` are **backward fields** as saved by
``PointCloudSequentialRegistration.save_result()``:
    field shape: (X, Y, Z, 1, 3) or (X, Y, Z, 3)
    field[x,y,z] = displacement that maps target voxel (x,y,z) → source space

For Lagrangian strain (source-frame property), we work in source coordinates.
The backward field u_back(x) = φ^{-1}(x) - x gives the forward displacement
as: u_fwd(x₀) ≈ −u_back(φ^{-1}(x₀)) ≈ −u_back(x₀ + u_back(x₀)).
For small deformations the approximation u_fwd ≈ −u_back is used, giving
symmetric strain estimates.

Output
------
``myo_sector_strain.csv`` with columns:
    frame_index, sector_id, sector_name,
    E_rr_mean, E_rr_std,
    E_cc_mean, E_cc_std,
    E_ll_mean, E_ll_std,
    E1_mean, E1_std,
    det_F_mean, n_voxels
"""

from __future__ import annotations

import csv
import glob
import os

import nibabel as nib
import numpy as np
from scipy import ndimage


MYO_LABEL = 2
LV_LABEL = 3


def load_displacement_field(path: str) -> np.ndarray:
    """Load a single ``df_t*.nii.gz`` displacement field.

    Returns
    -------
    field : (X, Y, Z, 3) float32 array — displacement in voxel units.
    """
    data = nib.load(path).get_fdata().astype(np.float32)
    if data.ndim == 5 and data.shape[3] == 1 and data.shape[4] == 3:
        data = data[:, :, :, 0, :]         # (X, Y, Z, 3)
    if data.ndim != 4 or data.shape[3] != 3:
        raise ValueError("Unexpected displacement field shape %s in %s" % (data.shape, path))
    return data


def load_all_displacement_fields(result_dir: str) -> list[np.ndarray]:
    """Load all ``df_t*.nii.gz`` fields in numerical order."""
    paths = sorted(
        glob.glob(os.path.join(result_dir, "df_t*.nii.gz")),
        key=lambda p: int(
            os.path.basename(p).replace("df_t", "").replace(".nii.gz", "")
        ),
    )
    if not paths:
        raise FileNotFoundError("No df_t*.nii.gz in %s" % result_dir)
    return [load_displacement_field(p) for p in paths]


def _deformation_gradient(u: np.ndarray, voxel_spacing: np.ndarray) -> np.ndarray:
    """Compute deformation gradient tensor F = I + ∇u at every voxel.

    Parameters
    ----------
    u : (X, Y, Z, 3) displacement field in mm units.
    voxel_spacing : (3,) spacing in mm.

    Returns
    -------
    F : (X, Y, Z, 3, 3) tensor — F[x,y,z,i,j] = dφ_i/dx_j
    """
    X, Y, Z, _ = u.shape
    F = np.zeros((X, Y, Z, 3, 3), dtype=np.float32)
    # Identity part
    for i in range(3):
        F[:, :, :, i, i] = 1.0
    # Gradient of each displacement component along each axis
    for i in range(3):           # displacement component
        for j, (axis, sp) in enumerate(zip([0, 1, 2], voxel_spacing)):
            grad = np.gradient(u[:, :, :, i], sp, axis=axis)
            F[:, :, :, i, j] += grad.astype(np.float32)
    return F


def _green_lagrange(F: np.ndarray) -> np.ndarray:
    """Green–Lagrange strain E = ½(FᵀF − I).

    Parameters
    ----------
    F : (X, Y, Z, 3, 3)

    Returns
    -------
    E : (X, Y, Z, 3, 3)
    """
    # FᵀF: einsum 'xyzji,xyzjk->xyzik'
    FtF = np.einsum("...ji,...jk->...ik", F, F)
    E = np.zeros_like(FtF)
    for i in range(3):
        for k in range(3):
            E[:, :, :, i, k] = 0.5 * FtF[:, :, :, i, k]
            if i == k:
                E[:, :, :, i, k] -= 0.5
    return E


def _lv_centroid_3d(label_vol: np.ndarray) -> np.ndarray:
    """3D centroid of LV (or MYO) in voxel space."""
    lv = label_vol == LV_LABEL
    if np.any(lv):
        return np.asarray(ndimage.center_of_mass(lv), dtype=np.float64)
    myo = label_vol == MYO_LABEL
    if np.any(myo):
        return np.asarray(ndimage.center_of_mass(myo), dtype=np.float64)
    cx, cy, cz = [s / 2.0 for s in label_vol.shape]
    return np.asarray([cx, cy, cz], dtype=np.float64)


def _cardiac_frame(
        voxel_coords: np.ndarray,
        centroid: np.ndarray,
        voxel_spacing: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build cardiac coordinate frame at each MYO voxel.

    Parameters
    ----------
    voxel_coords : (M, 3) integer indices of MYO voxels (x, y, z).
    centroid : (3,) LV centroid in voxel space.
    voxel_spacing : (3,) mm per voxel.

    Returns
    -------
    e_r, e_c, e_l : each (M, 3) unit vectors in voxel-mm space.
        e_r  — radial (outward from centroid, in short-axis plane)
        e_c  — circumferential (tangent in short-axis plane)
        e_l  — longitudinal (along long axis = z direction)
    """
    pts_mm = voxel_coords.astype(np.float64) * voxel_spacing[None, :]
    ctr_mm = centroid * voxel_spacing
    diff = pts_mm - ctr_mm[None, :]

    # Longitudinal direction: (0, 0, 1) in voxel space
    e_l = np.zeros_like(diff)
    e_l[:, 2] = 1.0

    # Project diff to short-axis plane (remove z component)
    diff_sa = diff.copy()
    diff_sa[:, 2] = 0.0
    r = np.linalg.norm(diff_sa, axis=1, keepdims=True)
    r = np.where(r < 1e-8, 1.0, r)
    e_r = diff_sa / r  # (M, 3) radial outward

    # Circumferential: cross(e_l, e_r)
    e_c = np.cross(e_l, e_r)  # (M, 3)
    c_norm = np.linalg.norm(e_c, axis=1, keepdims=True)
    c_norm = np.where(c_norm < 1e-8, 1.0, c_norm)
    e_c = e_c / c_norm

    return e_r.astype(np.float32), e_c.astype(np.float32), e_l.astype(np.float32)


def _project_strain(E_vox: np.ndarray,
                    e_r: np.ndarray,
                    e_c: np.ndarray,
                    e_l: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project strain tensor onto cardiac frame and compute principal strain.

    Parameters
    ----------
    E_vox : (M, 3, 3) strain tensors at M MYO voxels.
    e_r, e_c, e_l : (M, 3) unit vectors.

    Returns
    -------
    E_rr, E_cc, E_ll, E1 : each (M,) float32.
    """
    # E_rr = eᵣᵀ E eᵣ
    def _project_scalar(e, E):
        # (M, 3) x (M, 3, 3) → (M, 3)  then dot with e again
        Ee = np.einsum("...i,...ij->...j", e, E)
        return np.einsum("...i,...i->...", Ee, e)

    E_rr = _project_scalar(e_r, E_vox)
    E_cc = _project_scalar(e_c, E_vox)
    E_ll = _project_scalar(e_l, E_vox)

    # Principal strain: largest eigenvalue of E at each voxel
    eigvals = np.linalg.eigvalsh(E_vox)   # (M, 3), sorted ascending
    E1 = eigvals[:, 2]                    # largest eigenvalue

    return (E_rr.astype(np.float32),
            E_cc.astype(np.float32),
            E_ll.astype(np.float32),
            E1.astype(np.float32))


def compute_myo_strain_at_frame(
        displacement_field: np.ndarray,
        label_vol: np.ndarray,
        region_id_vol: np.ndarray,
        voxel_spacing: np.ndarray,
        unique_sector_ids: np.ndarray,
        frame_index: int) -> list[dict]:
    """Compute strain for all MYO sectors at one time frame.

    Parameters
    ----------
    displacement_field : (X, Y, Z, 3) in physical mm units.
    label_vol : (X, Y, Z) label mask for this frame (used for centroid).
    region_id_vol : (X, Y, Z) region IDs mapped back to voxel space.
    voxel_spacing : (3,) mm.
    unique_sector_ids : sector IDs to iterate over (MYO only, values 1–N).
    frame_index : original cardiac frame index.

    Returns
    -------
    List of per-sector dicts.
    """
    # Convert backward field to approximate forward displacement
    # u_forward ≈ -u_backward (small displacement approximation)
    u_fwd = -displacement_field                   # (X, Y, Z, 3)

    # Deformation gradient in physical coordinates
    F = _deformation_gradient(u_fwd, voxel_spacing)  # (X, Y, Z, 3, 3)
    E_full = _green_lagrange(F)                       # (X, Y, Z, 3, 3)
    det_F = np.linalg.det(F)                          # (X, Y, Z)

    myo_mask = label_vol == MYO_LABEL
    if not np.any(myo_mask):
        return []

    centroid = _lv_centroid_3d(label_vol)
    myo_coords = np.argwhere(myo_mask)           # (M_myo, 3)
    e_r, e_c, e_l = _cardiac_frame(myo_coords, centroid, voxel_spacing)

    E_myo = E_full[myo_coords[:, 0], myo_coords[:, 1], myo_coords[:, 2]]  # (M, 3, 3)
    det_myo = det_F[myo_coords[:, 0], myo_coords[:, 1], myo_coords[:, 2]]  # (M,)
    region_myo = region_id_vol[
        myo_coords[:, 0], myo_coords[:, 1], myo_coords[:, 2]]              # (M,)

    E_rr, E_cc, E_ll, E1 = _project_strain(E_myo, e_r, e_c, e_l)

    rows = []
    from CardiacRegionLabeling import region_name as _region_name
    for sid in unique_sector_ids:
        mask = region_myo == sid
        if not np.any(mask):
            continue
        rows.append({
            "frame_index": int(frame_index),
            "sector_id": int(sid),
            "sector_name": _region_name(int(sid)),
            "E_rr_mean": float(np.mean(E_rr[mask])),
            "E_rr_std": float(np.std(E_rr[mask])),
            "E_cc_mean": float(np.mean(E_cc[mask])),
            "E_cc_std": float(np.std(E_cc[mask])),
            "E_ll_mean": float(np.mean(E_ll[mask])),
            "E_ll_std": float(np.std(E_ll[mask])),
            "E1_mean": float(np.mean(E1[mask])),
            "E1_std": float(np.std(E1[mask])),
            "det_F_mean": float(np.mean(det_myo[mask])),
            "det_F_negative_frac": float(np.mean(det_myo[mask] <= 0)),
            "n_voxels": int(np.sum(mask)),
        })
    return rows


def build_region_id_volume(
        label_vol: np.ndarray,
        point_voxel_coords: np.ndarray,
        region_id_points: np.ndarray) -> np.ndarray:
    """Project material-point region IDs back to voxel space via nearest neighbour.

    For each MYO voxel, find the nearest material point and assign its
    region_id to the voxel.

    Parameters
    ----------
    label_vol : (X, Y, Z) label volume.
    point_voxel_coords : (N, 3) float — voxel coords of all material points.
    region_id_points : (N,) int16 — region IDs of material points.

    Returns
    -------
    region_vol : (X, Y, Z) int16 — region ID at each voxel (0 = unassigned).
    """
    region_vol = np.zeros(label_vol.shape, dtype=np.int16)
    myo_mask = label_vol == MYO_LABEL
    if not np.any(myo_mask):
        return region_vol

    myo_voxels = np.argwhere(myo_mask).astype(np.float32)   # (M, 3)

    # Filter points to MYO only
    myo_pts_mask = region_id_points >= 1  # MYO sector IDs are 1..N
    # Exclude RV region IDs (≥101)
    myo_pts_mask = myo_pts_mask & (region_id_points < 100)
    if not np.any(myo_pts_mask):
        return region_vol

    pts = point_voxel_coords[myo_pts_mask].astype(np.float32)    # (K, 3)
    ids = region_id_points[myo_pts_mask]                          # (K,)

    # Nearest-neighbour assignment using brute-force (M × K usually small)
    # For large volumes use KD-tree
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    distances, indices = tree.query(myo_voxels, k=1, workers=1)
    nn_ids = ids[indices]

    myo_coords = np.argwhere(myo_mask)
    region_vol[myo_coords[:, 0], myo_coords[:, 1], myo_coords[:, 2]] = nn_ids
    return region_vol


def compute_myo_strain_sequence(
        displacement_fields: list[np.ndarray],
        labels_4d: np.ndarray,
        point_voxel_coords_ed: np.ndarray,
        region_id_points: np.ndarray,
        voxel_spacing: np.ndarray,
        frame_indices: np.ndarray | None = None) -> list[dict]:
    """Compute MYO strain for all frames.

    Parameters
    ----------
    displacement_fields:
        List of T-1 backward displacement fields (X, Y, Z, 3) in mm.
        Indexed as [df_t001, df_t002, ...] (frame 0 has no field).
    labels_4d:
        (T, X, Y, Z) label sequence.
    point_voxel_coords_ed:
        (N, 3) voxel coordinates of all material points at ED frame 0.
    region_id_points:
        (N,) MYO sector IDs (0 for non-MYO points).
    voxel_spacing:
        (3,) mm.
    frame_indices:
        (T,) original cardiac frame indices.

    Returns
    -------
    List of per-(frame, sector) dicts.
    """
    T = labels_4d.shape[0]
    if frame_indices is None:
        frame_indices = np.arange(T, dtype=np.int32)

    # Identify all valid MYO sector IDs
    unique_sector_ids = np.unique(region_id_points)
    unique_sector_ids = unique_sector_ids[(unique_sector_ids >= 1) &
                                          (unique_sector_ids < 100)]

    all_rows: list[dict] = []
    # Frame 0 (ED): strain is zero by definition — skip or write zeros
    zero_row_done = False
    for t, df in enumerate(displacement_fields, start=1):
        label_vol = labels_4d[t]
        # Build region_id volume by projecting point region IDs to voxels
        # We use ED point positions (Lagrangian — region IDs don't move)
        region_vol = build_region_id_volume(
            label_vol, point_voxel_coords_ed, region_id_points
        )
        # df is in voxel units; convert to mm
        df_mm = df * voxel_spacing[None, None, None, :]
        rows = compute_myo_strain_at_frame(
            df_mm, label_vol, region_vol, voxel_spacing,
            unique_sector_ids, int(frame_indices[t]),
        )
        if not zero_row_done and t == 1:
            # Insert ED zero-strain row
            for sid in unique_sector_ids:
                all_rows.append({
                    "frame_index": int(frame_indices[0]),
                    "sector_id": int(sid),
                    "sector_name": str(sid),
                    "E_rr_mean": 0.0, "E_rr_std": 0.0,
                    "E_cc_mean": 0.0, "E_cc_std": 0.0,
                    "E_ll_mean": 0.0, "E_ll_std": 0.0,
                    "E1_mean": 0.0, "E1_std": 0.0,
                    "det_F_mean": 1.0, "det_F_negative_frac": 0.0,
                    "n_voxels": int(np.sum(region_id_points == sid)),
                })
            zero_row_done = True
        all_rows.extend(rows)
    return all_rows


def save_myo_strain(output_dir: str, rows: list[dict]) -> str:
    """Save ``myo_sector_strain.csv``."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "myo_sector_strain.csv")
    fieldnames = [
        "frame_index", "sector_id", "sector_name",
        "E_rr_mean", "E_rr_std",
        "E_cc_mean", "E_cc_std",
        "E_ll_mean", "E_ll_std",
        "E1_mean", "E1_std",
        "det_F_mean", "det_F_negative_frac",
        "n_voxels",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path
