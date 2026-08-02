import unittest

import numpy as np
import torch

from GaussianSplattingCorrection import (
    combine_pointcloud_topology_uncertainty,
    derive_topology_uncertainty,
    gaussian_splat_to_grid,
    label_probability_splat,
)
from PointCloudNetwork import PointODEVelocityField
from PointCloudRegistration import (
    frame_to_point_cloud,
    point_trajectory_to_dense_backward_field,
    warp_with_backward_field,
)
from PointCloudTopology import GUDHIPointCloudTopologyTracker


class PointCloudRegistrationTests(unittest.TestCase):
    @staticmethod
    def make_valid_cardiac_slice(shape=(31, 31), center=(15, 15)):
        yy, xx = np.indices(shape)
        radius = np.hypot(yy - center[0], xx - center[1])
        labels = np.zeros(shape, dtype=np.int16)
        labels[np.logical_and(radius <= 9, radius > 5)] = 2
        labels[radius <= 5] = 3
        return labels

    def test_dense_frame_conversion_preserves_coordinates_features_and_labels(self):
        frame = np.arange(20, dtype=np.float32).reshape(4, 5)
        labels = np.zeros((4, 5), dtype=np.int16)
        labels[1:3, 2:4] = 3
        cloud = frame_to_point_cloud(frame, sampling="dense", labels=labels)
        self.assertEqual(cloud["points"].shape, (20, 2))
        self.assertEqual(cloud["features"].shape, (20, 2))
        self.assertEqual(cloud["labels"].shape, (20,))
        np.testing.assert_allclose(cloud["points"].min(axis=0), [-1.0, -1.0])
        np.testing.assert_allclose(cloud["points"].max(axis=0), [1.0, 1.0])

    def test_label_points_are_retained_by_sparse_sampling(self):
        frame = np.zeros((12, 12), dtype=np.float32)
        labels = np.zeros_like(frame, dtype=np.int16)
        labels[4:6, 5:7] = 2
        cloud = frame_to_point_cloud(
            frame,
            num_points=20,
            sampling="uniform",
            seed=4,
            labels=labels,
            retain_label_points=True,
        )
        self.assertEqual(int(np.sum(cloud["labels"] == 2)), 4)

    def test_pointode_velocity_is_full_resolution_and_differentiable(self):
        cloud = frame_to_point_cloud(np.eye(8, dtype=np.float32), num_points=32, seed=1)
        points = torch.from_numpy(cloud["points"])
        features = torch.from_numpy(cloud["features"])
        model = PointODEVelocityField(
            points,
            features,
            hidden_channels=16,
            coarse_channels=24,
            coarse_points=8,
            neighbors=4,
            ode_iterations=2,
        )
        state = points.unsqueeze(0).requires_grad_(True)
        velocity = model(state, torch.tensor(0.5))
        self.assertEqual(velocity.shape, state.shape)
        self.assertTrue(torch.isfinite(velocity).all())
        velocity.square().mean().backward()
        self.assertIsNotNone(state.grad)

    def test_forward_particles_create_backward_translation_field(self):
        yy, xx = np.meshgrid(np.arange(7), np.arange(7), indexing="ij")
        source_voxel = np.stack([yy, xx], axis=-1).reshape(-1, 2).astype(np.float32)
        source = source_voxel / 3.0 - 1.0
        deformed_voxel = source_voxel + np.asarray([1.0, 0.0], dtype=np.float32)
        deformed = deformed_voxel / 3.0 - 1.0
        field = point_trajectory_to_dense_backward_field(source, deformed, (7, 7), neighbors=1)
        np.testing.assert_allclose(field[2:7, :, 0], -1.0, atol=1e-5)
        np.testing.assert_allclose(field[2:7, :, 1], 0.0, atol=1e-5)

        label = np.zeros((7, 7), dtype=np.int16)
        label[2, 3] = 1
        warped = warp_with_backward_field(label, field, order=0)
        self.assertEqual(int(warped[3, 3]), 1)

    def test_gaussian_splat_reconstructs_point_values_and_probabilities(self):
        centers = np.asarray([[2.0, 2.0], [5.0, 5.0]], dtype=np.float32)
        values = np.asarray([1.5, 4.0], dtype=np.float32)
        rendered, density = gaussian_splat_to_grid(
            centers, values, (8, 8), scales=np.asarray([0.5, 0.5]), neighbors=2
        )
        self.assertAlmostEqual(float(rendered[2, 2]), 1.5, places=3)
        self.assertAlmostEqual(float(rendered[5, 5]), 4.0, places=3)
        self.assertGreater(float(density[2, 2]), 0.0)

        probabilities, _, label_values = label_probability_splat(
            centers,
            np.asarray([2, 3]),
            (8, 8),
            scales=np.asarray([0.5, 0.5]),
            neighbors=2,
        )
        self.assertEqual(int(label_values[np.argmax(probabilities[2, 2])]), 2)
        self.assertEqual(int(label_values[np.argmax(probabilities[5, 5])]), 3)

    def test_topology_uncertainty_only_activates_for_invalid_slice(self):
        valid = self.make_valid_cardiac_slice()
        uncertainty, rows = derive_topology_uncertainty(valid)
        self.assertEqual(int(rows[0]["topology_ok"]), 1)
        self.assertEqual(float(uncertainty.sum()), 0.0)

        invalid = valid.copy()
        invalid[2:4, 2:4] = 2
        uncertainty, rows = derive_topology_uncertainty(invalid)
        self.assertEqual(int(rows[0]["topology_ok"]), 0)
        self.assertGreater(float(uncertainty.sum()), 0.0)

    def test_gudhi_tracks_persistent_loop_and_translation_invariance(self):
        angle = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
        circle = np.stack([np.cos(angle), np.sin(angle)], axis=1).astype(np.float32)
        translated = circle + np.asarray([0.3, -0.2], dtype=np.float32)
        tracker = GUDHIPointCloudTopologyTracker(
            homology_dimensions=(0, 1),
            max_points=48,
            min_persistence=0.05,
            drift_scale=0.1,
        )
        tracking = tracker.track(np.stack([circle, translated], axis=0))
        h1_rows = [
            row for row in tracking["feature_rows"]
            if row["homology_dimension"] == 1
        ]
        self.assertEqual(h1_rows[0]["feature_count"], 1)
        self.assertEqual(h1_rows[1]["feature_count"], 1)
        self.assertAlmostEqual(h1_rows[1]["bottleneck_to_source"], 0.0, places=5)
        self.assertAlmostEqual(float(tracking["uncertainty_scores"][1]), 0.0, places=5)

    def test_persistence_drift_is_projected_to_label_boundary(self):
        labels = self.make_valid_cardiac_slice()
        base = np.zeros(labels.shape, dtype=np.float32)
        combined = combine_pointcloud_topology_uncertainty(
            base, labels, pointcloud_uncertainty_score=0.75, boundary_radius=2
        )
        self.assertGreater(float(combined.sum()), 0.0)
        self.assertEqual(float(combined[0, 0]), 0.0)


if __name__ == "__main__":
    unittest.main()
