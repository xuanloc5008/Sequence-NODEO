"""Aggregate per-frame topology and point-cloud uncertainty into mechanics CSV.

Reads:
    * ``merged_pointcloud_topology_uncertainty.csv``
      (from MergeBidirectionalPointCloudResults)
    * point_confidence array (T, N) from MaterialPointAssignment

Writes:
    * ``mechanics_uncertainty.csv``

Columns:
    frame_index, role, direction,
    topology_uncertainty_score,
    point_confidence_mean, point_confidence_std,
    point_confidence_min,
    combined_uncertainty   (geometric mean of topology_unc and 1−pt_conf_mean)
"""

from __future__ import annotations

import csv
import os

import numpy as np


def load_topology_uncertainty(path: str) -> dict[int, dict]:
    """Load merged_pointcloud_topology_uncertainty.csv.

    Returns
    -------
    dict mapping frame_index → row dict.
    """
    result: dict[int, dict] = {}
    if not os.path.exists(path):
        return result
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            fi = int(row["frame_index"])
            result[fi] = {
                "role": row.get("role", ""),
                "direction": row.get("direction", ""),
                "topology_uncertainty_score": float(row.get("uncertainty_score", "nan")),
            }
    return result


def compute_mechanics_uncertainty(
        point_confidence: np.ndarray,
        frame_indices: np.ndarray,
        topology_uncertainty_path: str | None = None) -> list[dict]:
    """Build uncertainty table combining topology and point-cloud confidence.

    Parameters
    ----------
    point_confidence : (T, N) float32 — per-point per-frame confidence.
    frame_indices : (T,) int — original cardiac frame indices.
    topology_uncertainty_path : path to merged_pointcloud_topology_uncertainty.csv.

    Returns
    -------
    List of per-frame dicts.
    """
    T = point_confidence.shape[0]
    topo_data = (
        load_topology_uncertainty(topology_uncertainty_path)
        if topology_uncertainty_path
        else {}
    )

    rows: list[dict] = []
    for t in range(T):
        fi = int(frame_indices[t])
        conf_t = point_confidence[t]
        topo_row = topo_data.get(fi, {})
        topo_unc = float(topo_row.get("topology_uncertainty_score", "nan"))
        conf_mean = float(np.mean(conf_t))
        # Combined: high when topology is uncertain OR confidence is low
        if np.isfinite(topo_unc):
            combined = float(np.sqrt(topo_unc * max(1.0 - conf_mean, 0.0)))
        else:
            combined = float(1.0 - conf_mean)
        rows.append({
            "frame_index": fi,
            "role": topo_row.get("role", ""),
            "direction": topo_row.get("direction", ""),
            "topology_uncertainty_score": topo_unc,
            "point_confidence_mean": conf_mean,
            "point_confidence_std": float(np.std(conf_t)),
            "point_confidence_min": float(np.min(conf_t)),
            "combined_uncertainty": combined,
        })
    return rows


def save_mechanics_uncertainty(output_dir: str, rows: list[dict]) -> str:
    """Save ``mechanics_uncertainty.csv``."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "mechanics_uncertainty.csv")
    fieldnames = [
        "frame_index", "role", "direction",
        "topology_uncertainty_score",
        "point_confidence_mean", "point_confidence_std", "point_confidence_min",
        "combined_uncertainty",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path
