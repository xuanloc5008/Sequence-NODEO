"""Assign material points to anatomical masks and compute per-point confidence.

At each frame t, each PointODE material point is checked against the 4D label
mask.  Points inside their expected anatomical region get confidence 1.0.
Points outside are penalised by an exponential distance decay so that they
contribute less to regional mechanics averages without being hard-excluded.

The ``point_id`` index is NEVER altered; no points are added or removed.

Convention
----------
* points are in **normalised** coordinates in [-1, 1]^3 as stored in
  ``pointcloud_trajectory.npz`` (key ``states``).
* Labels are in voxel space [X, Y, Z] with label values 1=RV, 2=MYO, 3=LV.
* ``voxel_spacing`` is (sx, sy, sz) in mm.
"""

from __future__ import annotations

import csv
import os

import numpy as np
from scipy import ndimage


RV_LABEL = 1
MYO_LABEL = 2
LV_LABEL = 3

# Map from source label → which label(s) the point "belongs to"
LABEL_FOR_STRUCTURE = {
    RV_LABEL: RV_LABEL,
    MYO_LABEL: MYO_LABEL,
    LV_LABEL: LV_LABEL,
}


def normalized_to_voxel(points_normalized: np.ndarray,
                         spatial_shape: tuple[int, ...]) -> np.ndarray:
    """Convert normalised [-1,1] coordinates to voxel indices [0, shape-1].

    Parameters
    ----------
    points_normalized:
        Array of shape [..., D] with values in [-1, 1].
    spatial_shape:
        Spatial dimensions (X, Y, Z) of the label volume.

    Returns
    -------
    Array of same shape, with voxel float coordinates.
    """
    shape = np.asarray(spatial_shape, dtype=np.float64)
    pts = np.asarray(points_normalized, dtype=np.float64)
    return (pts + 1.0) / 2.0 * (shape - 1)


def _sample_labels_at_points(
        label_volume: np.ndarray,
        voxel_coords: np.ndarray,
        order: int = 0) -> np.ndarray:
    """Sample label values at sub-voxel positions using nearest-neighbour.

    Parameters
    ----------
    label_volume:
        Integer label array of shape (X, Y, Z).
    voxel_coords:
        Float array of shape (N, 3) with voxel-space coordinates.
    order:
        Interpolation order (0 = nearest, 1 = linear for float volumes).

    Returns
    -------
    Integer labels at each point, shape (N,).
    """
    coords = np.asarray(voxel_coords, dtype=np.float64)
    shape = np.asarray(label_volume.shape, dtype=np.float64)
    # Clip to valid range
    coords = np.clip(coords, 0, shape - 1)
    sampled = ndimage.map_coordinates(
        label_volume.astype(np.float64),
        coords.T,
        order=order,
        mode="nearest",
    )
    return np.round(sampled).astype(np.int16)


def _distance_to_label_mm(
        label_volume: np.ndarray,
        target_label: int,
        voxel_spacing: np.ndarray) -> np.ndarray:
    """Compute Euclidean distance (mm) from every voxel to the nearest voxel
    of ``target_label``.

    Returns
    -------
    Distance array of same shape as label_volume, in mm. Zero inside target.
    """
    mask = (label_volume == target_label).astype(np.float32)
    if not np.any(mask):
        return np.full(label_volume.shape, np.inf, dtype=np.float32)
    # scipy edt gives distance in voxel units scaled by spacing
    dist = ndimage.distance_transform_edt(1 - mask, sampling=voxel_spacing)
    return dist.astype(np.float32)


def _confidence_from_distance(
        dist_mm: np.ndarray,
        sigma_mm: float = 5.0) -> np.ndarray:
    """Gaussian confidence decay: 1.0 at dist=0, exp(-d²/(2σ²)) elsewhere."""
    return np.exp(-(dist_mm ** 2) / (2.0 * sigma_mm ** 2)).astype(np.float32)


def assign_points(
        states: np.ndarray,
        labels_4d: np.ndarray,
        source_labels: np.ndarray,
        spatial_shape: tuple[int, ...],
        voxel_spacing: tuple[float, ...],
        sigma_mm: float = 5.0,
        precomputed_distances: dict[int, list[np.ndarray]] | None = None,
) -> dict:
    """Assign each material point at each frame to an anatomical label and
    compute a confidence scalar.

    Parameters
    ----------
    states:
        Point trajectory, shape (T, N, 3), normalised coordinates.
    labels_4d:
        Label volume over time, shape (T, X, Y, Z), integer values 0/1/2/3.
    source_labels:
        Label of each point at the source (ED) frame, shape (N,).
        Used to define the "expected" label for confidence computation.
    spatial_shape:
        (X, Y, Z) of the label volume.
    voxel_spacing:
        Voxel size (sx, sy, sz) in mm.
    sigma_mm:
        Characteristic distance for confidence decay.
    precomputed_distances:
        Optional dict mapping label_value → list of T distance arrays
        (avoids recomputing edt every call during batch processing).

    Returns
    -------
    dict with:
        ``label_at_point`` : int16 array (T, N) — label sampled at each point
        ``point_confidence``: float32 array (T, N) — confidence ∈ (0, 1]
        ``expected_label``  : int16 array (N,) — source label per point
    """
    T, N, D = states.shape
    assert labels_4d.shape[0] == T, "labels_4d and states must have same T"
    spatial_shape = tuple(spatial_shape)
    voxel_spacing = np.asarray(voxel_spacing, dtype=np.float64)

    label_at_point = np.zeros((T, N), dtype=np.int16)
    point_confidence = np.zeros((T, N), dtype=np.float32)

    # Precompute distance maps for each frame and each expected label
    # to avoid redundant computation when multiple points share same label
    for t in range(T):
        label_vol = labels_4d[t]  # (X, Y, Z)
        vox_coords = normalized_to_voxel(states[t], spatial_shape)  # (N, 3)
        sampled = _sample_labels_at_points(label_vol, vox_coords, order=0)
        label_at_point[t] = sampled

        # Compute confidence per point based on distance to its expected label
        for unique_lbl in np.unique(source_labels):
            if unique_lbl == 0:
                # Background points: always low confidence
                mask = source_labels == 0
                point_confidence[t, mask] = 0.1
                continue
            mask = source_labels == unique_lbl
            if not np.any(mask):
                continue
            if precomputed_distances and unique_lbl in precomputed_distances:
                dist_vol = precomputed_distances[unique_lbl][t]
            else:
                dist_vol = _distance_to_label_mm(label_vol, int(unique_lbl), voxel_spacing)
            # Sample distance at each point of this label group
            pt_coords = vox_coords[mask]
            pt_dist = ndimage.map_coordinates(
                dist_vol.astype(np.float64),
                np.clip(pt_coords, 0, np.array(spatial_shape) - 1).T,
                order=1, mode="nearest",
            ).astype(np.float32)
            point_confidence[t, mask] = _confidence_from_distance(pt_dist, sigma_mm)

    return {
        "label_at_point": label_at_point,
        "point_confidence": point_confidence,
        "expected_label": source_labels.astype(np.int16),
    }


def save_assignment_summary(
        output_dir: str,
        assignment: dict,
        frame_indices: np.ndarray | None = None) -> str:
    """Save per-frame confidence summary CSV (one row per frame)."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "point_assignment_summary.csv")
    T = assignment["point_confidence"].shape[0]
    frames = frame_indices if frame_indices is not None else np.arange(T, dtype=np.int32)
    fieldnames = [
        "frame_index", "n_points",
        "confidence_mean", "confidence_std", "confidence_min",
        "frac_in_expected_label", "frac_background",
    ]
    rows = []
    conf = assignment["point_confidence"]
    lbl = assignment["label_at_point"]
    exp = assignment["expected_label"]
    for t in range(T):
        in_expected = np.sum(lbl[t] == exp) / max(len(exp), 1)
        in_bg = np.sum(lbl[t] == 0) / max(len(exp), 1)
        rows.append({
            "frame_index": int(frames[t]),
            "n_points": int(conf.shape[1]),
            "confidence_mean": float(np.mean(conf[t])),
            "confidence_std": float(np.std(conf[t])),
            "confidence_min": float(np.min(conf[t])),
            "frac_in_expected_label": float(in_expected),
            "frac_background": float(in_bg),
        })
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def load_trajectory(trajectory_npz_path: str) -> dict:
    """Load ``pointcloud_trajectory.npz`` and return its contents as a dict.

    Keys guaranteed present:
        ``states`` (T, N, 3), ``source_points`` (N, 3),
        ``source_sample_labels`` (N,), ``selected_frame_indices`` (T,),
        ``spatial_shape`` (3,), ``voxel_spacing`` (3,)
    """
    data = np.load(trajectory_npz_path, allow_pickle=False)
    return {
        "states": data["states"].astype(np.float32),
        "source_points": data["source_points"].astype(np.float32),
        "source_sample_labels": data.get("source_sample_labels",
                                          np.zeros(data["states"].shape[1],
                                                   dtype=np.int16)).astype(np.int16),
        "selected_frame_indices": data["selected_frame_indices"].astype(np.int32),
        "spatial_shape": tuple(int(v) for v in data["spatial_shape"]),
        "voxel_spacing": data["voxel_spacing"].astype(np.float32),
    }
