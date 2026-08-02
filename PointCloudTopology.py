"""Persistent-homology tracking for sequential PointODE point clouds.

GUDHI is used directly instead of giotto-tda because this workflow needs
low-level control over Rips persistence, diagram distances, fixed particle
subsampling, and per-frame diagnostics rather than a scikit-learn estimator
pipeline.
"""

import csv
import os

import gudhi
import numpy as np
from gudhi.sklearn.rips_persistence import RipsPersistence


def farthest_point_indices(points, count):
    """Deterministic FPS indices so the same particles are tracked over time."""
    points = np.asarray(points, dtype=np.float64)
    count = max(1, min(int(count), points.shape[0]))
    selected = np.empty(count, dtype=np.int64)
    centroid = points.mean(axis=0, keepdims=True)
    selected[0] = int(np.argmax(np.sum((points - centroid) ** 2, axis=1)))
    min_distance = np.sum((points - points[selected[0]]) ** 2, axis=1)
    for index in range(1, count):
        selected[index] = int(np.argmax(min_distance))
        distance = np.sum((points - points[selected[index]]) ** 2, axis=1)
        min_distance = np.minimum(min_distance, distance)
    return selected


def _finite_diagram(diagram):
    diagram = np.asarray(diagram, dtype=np.float64).reshape(-1, 2)
    return diagram[np.all(np.isfinite(diagram), axis=1)]


def diagram_features(diagram, min_persistence=0.02):
    diagram = np.asarray(diagram, dtype=np.float64).reshape(-1, 2)
    finite = _finite_diagram(diagram)
    lifetime = finite[:, 1] - finite[:, 0] if finite.size else np.empty(0)
    persistent = lifetime[lifetime >= float(min_persistence)]
    total = float(persistent.sum()) if persistent.size else 0.0
    if total > 0:
        probability = persistent / total
        entropy = float(-np.sum(probability * np.log(np.maximum(probability, 1e-12))))
    else:
        entropy = 0.0
    return {
        "feature_count": int(persistent.size),
        "essential_count": int(np.sum(~np.isfinite(diagram[:, 1]))) if diagram.size else 0,
        "total_persistence": total,
        "max_persistence": float(persistent.max()) if persistent.size else 0.0,
        "persistence_entropy": entropy,
    }


def bottleneck_distance(diagram_a, diagram_b):
    """Finite-part bottleneck distance; essential counts are tracked separately."""
    finite_a = _finite_diagram(diagram_a)
    finite_b = _finite_diagram(diagram_b)
    return float(gudhi.bottleneck_distance(finite_a, finite_b))


class GUDHIPointCloudTopologyTracker:
    def __init__(
            self,
            homology_dimensions=(0, 1),
            max_points=256,
            max_edge_length=np.inf,
            min_persistence=0.02,
            drift_scale=0.10,
            num_collapses="auto"):
        self.homology_dimensions = tuple(int(value) for value in homology_dimensions)
        self.max_points = max(8, int(max_points))
        self.max_edge_length = float(max_edge_length)
        self.min_persistence = float(min_persistence)
        self.drift_scale = max(float(drift_scale), 1e-8)
        self.estimator = RipsPersistence(
            homology_dimensions=self.homology_dimensions,
            threshold=self.max_edge_length,
            input_type="point cloud",
            num_collapses=num_collapses,
            homology_coeff_field=11,
            n_jobs=1,
        )

    def persistence_diagrams(self, points):
        points = np.asarray(points, dtype=np.float64)
        diagrams = self.estimator.fit_transform([points])[0]
        return {
            dimension: np.asarray(diagram, dtype=np.float64).reshape(-1, 2)
            for dimension, diagram in zip(self.homology_dimensions, diagrams)
        }

    def track(self, states, target_point_clouds=None):
        """Track topology of a single source-particle trajectory [T, N, D]."""
        states = np.asarray(states, dtype=np.float64)
        if states.ndim != 3:
            raise ValueError("states must have shape [T, N, D].")
        tracked_indices = farthest_point_indices(states[0], min(self.max_points, states.shape[1]))
        trajectory_diagrams = [
            self.persistence_diagrams(state[tracked_indices]) for state in states
        ]

        target_diagrams = [None] * states.shape[0]
        if target_point_clouds is not None:
            if len(target_point_clouds) != states.shape[0] - 1:
                raise ValueError("target_point_clouds must contain T - 1 point clouds.")
            for frame_index, target in enumerate(target_point_clouds, start=1):
                target = np.asarray(target, dtype=np.float64)
                target_indices = farthest_point_indices(
                    target, min(self.max_points, target.shape[0])
                )
                target_diagrams[frame_index] = self.persistence_diagrams(target[target_indices])

        rows = []
        uncertainty_scores = np.zeros(states.shape[0], dtype=np.float32)
        source_diagrams = trajectory_diagrams[0]
        for frame_index, diagrams in enumerate(trajectory_diagrams):
            raw_drift = 0.0
            total_weight = 0.0
            for dimension in self.homology_dimensions:
                diagram = diagrams[dimension]
                previous = trajectory_diagrams[max(frame_index - 1, 0)][dimension]
                source = source_diagrams[dimension]
                previous_distance = bottleneck_distance(diagram, previous)
                source_distance = bottleneck_distance(diagram, source)
                target_distance = np.nan
                if target_diagrams[frame_index] is not None:
                    target_distance = bottleneck_distance(
                        diagram, target_diagrams[frame_index][dimension]
                    )
                features = diagram_features(diagram, self.min_persistence)
                source_features = diagram_features(source, self.min_persistence)
                weight = 1.0 if dimension > 0 else 0.25
                dimension_drift = source_distance
                if np.isfinite(target_distance):
                    dimension_drift += 0.5 * target_distance
                dimension_drift += self.min_persistence * abs(
                    features["feature_count"] - source_features["feature_count"]
                )
                raw_drift += weight * dimension_drift
                total_weight += weight
                rows.append({
                    "frame": frame_index,
                    "homology_dimension": dimension,
                    **features,
                    "bottleneck_to_previous": previous_distance,
                    "bottleneck_to_source": source_distance,
                    "bottleneck_to_target": target_distance,
                })
            raw_drift /= max(total_weight, 1e-8)
            uncertainty_scores[frame_index] = 1.0 - np.exp(-raw_drift / self.drift_scale)

        return {
            "tracked_indices": tracked_indices,
            "trajectory_diagrams": trajectory_diagrams,
            "target_diagrams": target_diagrams,
            "feature_rows": rows,
            "uncertainty_scores": uncertainty_scores,
        }


def save_topology_tracking(savepath, tracking):
    os.makedirs(savepath, exist_ok=True)
    feature_path = os.path.join(savepath, "pointcloud_topology_features.csv")
    fieldnames = [
        "frame", "homology_dimension", "feature_count", "essential_count",
        "total_persistence", "max_persistence", "persistence_entropy",
        "bottleneck_to_previous", "bottleneck_to_source", "bottleneck_to_target",
    ]
    with open(feature_path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(tracking["feature_rows"])

    uncertainty_path = os.path.join(savepath, "pointcloud_topology_uncertainty.csv")
    np.savetxt(
        uncertainty_path,
        np.column_stack([
            np.arange(len(tracking["uncertainty_scores"]), dtype=np.int32),
            tracking["uncertainty_scores"],
        ]),
        delimiter=",",
        header="frame,uncertainty_score",
        comments="",
    )

    diagram_values = {
        "tracked_indices": tracking["tracked_indices"].astype(np.int64),
        "uncertainty_scores": tracking["uncertainty_scores"].astype(np.float32),
    }
    for frame_index, diagrams in enumerate(tracking["trajectory_diagrams"]):
        for dimension, diagram in diagrams.items():
            diagram_values["trajectory_t%03d_h%d" % (frame_index, dimension)] = diagram
    for frame_index, diagrams in enumerate(tracking["target_diagrams"]):
        if diagrams is None:
            continue
        for dimension, diagram in diagrams.items():
            diagram_values["target_t%03d_h%d" % (frame_index, dimension)] = diagram
    diagram_path = os.path.join(savepath, "pointcloud_persistence_diagrams.npz")
    np.savez_compressed(diagram_path, **diagram_values)
    return feature_path, uncertainty_path, diagram_path

