import unittest
from types import SimpleNamespace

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
    build_learning_rate_scheduler,
    cardiac_class_rois_from_source_label,
    cardiac_roi_from_source_label,
    combine_similarity_losses,
    frame_to_point_cloud,
    multiscale_dense_ncc_loss,
    multiscale_cardiac_edge_ncc_loss,
    normalized_grid,
    point_trajectory_to_gaussian_backward_field,
    point_trajectory_to_dense_backward_field,
    sequence_pointcloud_registration,
    warp_source_from_point_state,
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

    def test_class_boundary_sampling_reserves_each_class_quota(self):
        frame = np.random.default_rng(4).normal(size=(42, 42)).astype(np.float32)
        labels = np.zeros(frame.shape, dtype=np.int16)
        labels[3:15, 3:15] = 1
        labels[15:27, 15:27] = 2
        labels[27:39, 27:39] = 3
        cloud = frame_to_point_cloud(
            frame,
            num_points=120,
            sampling="gradient",
            seed=9,
            labels=labels,
            class_boundary_sampling=True,
            class_boundary_labels=(1, 2, 3),
            class_boundary_fraction=0.75,
            class_boundary_weights=(1.0, 1.0, 1.0),
        )
        self.assertEqual(cloud["points"].shape[0], 120)
        for label in (1, 2, 3):
            self.assertGreaterEqual(int(np.sum(cloud["labels"] == label)), 30)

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

    def test_gaussian_inference_field_matches_training_renderer(self):
        shape = (9, 9)
        source = normalized_grid(shape)
        voxel_shift = np.asarray([1.0, 0.0], dtype=np.float32)
        normalized_shift = voxel_shift * 2.0 / (np.asarray(shape, dtype=np.float32) - 1.0)
        deformed = source + normalized_shift
        field = point_trajectory_to_gaussian_backward_field(
            source, deformed, shape, sigma=1.0
        )
        np.testing.assert_allclose(field[2:8, 1:8, 0], -1.0, atol=2e-5)
        np.testing.assert_allclose(field[2:8, 1:8, 1], 0.0, atol=2e-5)

        label = np.zeros(shape, dtype=np.int16)
        label[3, 4] = 1
        warped = warp_with_backward_field(label, field, order=0)
        self.assertEqual(int(warped[4, 4]), 1)

    def test_cardiac_roi_dilates_only_inplane(self):
        labels = np.zeros((11, 11, 3), dtype=np.int16)
        labels[5, 5, 1] = 3
        roi = cardiac_roi_from_source_label(labels, dilation=2, soft_sigma=0.0)
        self.assertEqual(float(roi[5, 5, 0]), 0.0)
        self.assertEqual(float(roi[5, 5, 1]), 1.0)
        self.assertEqual(float(roi[3, 5, 1]), 1.0)
        self.assertEqual(float(roi[2, 5, 1]), 0.0)

    def test_classwise_cardiac_rois_are_independent_and_normalized(self):
        labels = np.zeros((21, 23, 3), dtype=np.int16)
        labels[4:8, 4:8, 1] = 1
        labels[9:13, 9:13, 1] = 2
        labels[14:18, 14:18, 1] = 3
        rois = cardiac_class_rois_from_source_label(
            labels, class_labels=(1, 2, 3), dilation=1, soft_sigma=0.5
        )
        self.assertEqual(rois.shape, (3, 21, 23, 3))
        np.testing.assert_allclose(rois.max(axis=(1, 2, 3)), 1.0, atol=1e-6)
        self.assertEqual(float(rois[:, :, :, 0].sum()), 0.0)
        self.assertEqual(float(rois[:, :, :, 2].sum()), 0.0)

    def test_plateau_scheduler_reduces_learning_rate_to_configured_floor(self):
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.Adam([parameter], lr=0.01)
        config = SimpleNamespace(
            lr_scheduler="plateau",
            lr_scheduler_factor=0.5,
            lr_scheduler_patience=0,
            lr_scheduler_threshold=1e-5,
            min_learning_rate=0.004,
        )
        scheduler = build_learning_rate_scheduler(optimizer, config)
        scheduler.step(1.0)
        scheduler.step(1.0)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0.005)
        scheduler.step(1.0)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0.004)

    def test_registration_smoke_with_class_balancing_and_scheduler(self):
        shape = (18, 18)
        yy, xx = np.indices(shape)
        source = np.exp(-((yy - 9) ** 2 + (xx - 9) ** 2) / 28).astype(np.float32)
        target = np.roll(source, 1, axis=1).copy()
        labels = np.zeros(shape, dtype=np.int16)
        labels[3:8, 3:8] = 1
        labels[7:12, 7:12] = 2
        labels[12:17, 12:17] = 3
        config = SimpleNamespace(
            num_points=72,
            point_sampling="gradient",
            seed=0,
            retain_source_label_points=False,
            class_boundary_sampling=True,
            class_boundary_labels=[1, 2, 3],
            class_boundary_fraction=0.75,
            class_boundary_weights=[1.0, 1.0, 1.0],
            lambda_dense_ncc=0.05,
            lambda_endpoint=0.10,
            lambda_cardiac_edge_ncc=0.10,
            cardiac_edge_labels=[1, 2, 3],
            cardiac_edge_class_weights=[2.0, 1.0, 1.0],
            cardiac_roi_dilation=1,
            cardiac_roi_soft_sigma=0.5,
            ncc_scales=[1, 2],
            ncc_window=3,
            dense_splat_sigma=1.0,
            frame_times=torch.tensor([0.0, 1.0]),
            point_hidden_channels=8,
            point_coarse_channels=12,
            point_coarse_points=16,
            point_neighbors=4,
            point_ode_iterations=1,
            point_bottleneck_ratio=2,
            velocity_scale=0.10,
            point_smoothing_passes=0,
            steps_per_interval=1,
            STEP_SIZE=1.0,
            ode_solver="Euler",
            no_adjoint=True,
            lr=0.001,
            lr_scheduler="plateau",
            lr_scheduler_factor=0.5,
            lr_scheduler_patience=0,
            lr_scheduler_threshold=1e-5,
            min_learning_rate=0.00025,
            epoches=2,
            lambda_feature=0.10,
            chamfer_chunk_size=64,
            lambda_smooth=0.01,
            lambda_rigid=0.01,
            lambda_acceleration=0.01,
            lambda_v=0.0001,
            grad_clip=1.0,
            print_every=1,
            early_stopping_delta=1e-8,
            early_stopping_patience=10,
        )
        result = sequence_pointcloud_registration(
            config,
            torch.device("cpu"),
            np.stack([source, target]),
            source_labels=labels,
        )
        self.assertIsNotNone(result)
        np.testing.assert_array_equal(result["cardiac_edge_class_labels"], [1, 2, 3])
        self.assertEqual(result["cardiac_edge_class_losses"].shape, (3,))
        self.assertTrue(result["class_boundary_sampling"])
        for label in (1, 2, 3):
            self.assertGreater(
                int(np.sum(result["source_sample_labels"] == label)), 0
            )
        self.assertTrue(np.isfinite(result["loss"]))

    def test_differentiable_dense_splat_identity_and_gradient(self):
        shape = (9, 11)
        points = torch.from_numpy(normalized_grid(shape)).unsqueeze(0)
        deformed = points.clone().requires_grad_(True)
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, shape[0]),
            torch.linspace(-1.0, 1.0, shape[1]),
            indexing="ij",
        )
        source = torch.exp(-5.0 * (yy.square() + xx.square()))[None, None]
        warped = warp_source_from_point_state(source, points, deformed, sigma=1.0)
        torch.testing.assert_close(warped, source, atol=2e-6, rtol=2e-6)

        target = torch.roll(source, shifts=1, dims=2)
        loss = multiscale_dense_ncc_loss(warped, target, scales=(1, 2), window=3)
        loss.backward()
        self.assertIsNotNone(deformed.grad)
        self.assertTrue(torch.isfinite(deformed.grad).all())
        self.assertGreater(float(deformed.grad.abs().sum()), 0.0)

    def test_multiscale_dense_ncc_prefers_identical_images(self):
        generator = torch.Generator().manual_seed(7)
        target = torch.rand((1, 1, 16, 18, 5), generator=generator)
        identical = multiscale_dense_ncc_loss(
            target, target, scales=(1, 2, 4), window=5
        )
        mismatched = multiscale_dense_ncc_loss(
            torch.roll(target, shifts=2, dims=2),
            target,
            scales=(1, 2, 4),
            window=5,
        )
        self.assertLess(float(identical), 1e-4)
        self.assertGreater(float(mismatched), float(identical) + 0.05)

    def test_cardiac_edge_ncc_is_roi_weighted_and_differentiable(self):
        yy, xx = torch.meshgrid(
            torch.arange(20, dtype=torch.float32),
            torch.arange(22, dtype=torch.float32),
            indexing="ij",
        )
        target = (((yy - 10).square() + (xx - 11).square()) < 25).float()[None, None]
        predicted = target.clone().requires_grad_(True)
        roi = torch.zeros_like(target)
        roi[:, :, 3:18, 4:19] = 1.0
        identical = multiscale_cardiac_edge_ncc_loss(
            predicted, target, roi, scales=(1, 2), window=5
        )
        shifted = multiscale_cardiac_edge_ncc_loss(
            torch.roll(predicted, shifts=2, dims=2),
            target,
            roi,
            scales=(1, 2),
            window=5,
        )
        self.assertLess(float(identical.detach()), float(shifted.detach()))
        shifted.backward()
        self.assertTrue(torch.isfinite(predicted.grad).all())
        self.assertGreater(float(predicted.grad.abs().sum()), 0.0)

    def test_differentiable_dense_splat_supports_3d_volume(self):
        shape = (7, 8, 3)
        points = torch.from_numpy(normalized_grid(shape)).unsqueeze(0)
        deformed = points.clone().requires_grad_(True)
        source = torch.rand((1, 1) + shape, generator=torch.Generator().manual_seed(11))
        warped = warp_source_from_point_state(source, points, deformed, sigma=1.0)
        torch.testing.assert_close(warped, source, atol=2e-6, rtol=2e-6)
        target = torch.roll(source, shifts=1, dims=3)
        loss = multiscale_dense_ncc_loss(warped, target, scales=(1, 2), window=3)
        loss.backward()
        self.assertTrue(torch.isfinite(deformed.grad).all())
        self.assertGreater(float(deformed.grad.abs().sum()), 0.0)

    def test_direct_endpoint_loss_adds_final_frame_gradient(self):
        chamfer = [
            torch.tensor(1.0, requires_grad=True),
            torch.tensor(3.0, requires_grad=True),
        ]
        ncc = [
            torch.tensor(2.0, requires_grad=True),
            torch.tensor(4.0, requires_grad=True),
        ]
        combined, mean_chamfer, mean_ncc, endpoint = combine_similarity_losses(
            chamfer,
            ncc,
            lambda_dense_ncc=0.1,
            lambda_endpoint=0.2,
        )
        self.assertAlmostEqual(float(mean_chamfer.detach()), 2.0)
        self.assertAlmostEqual(float(mean_ncc.detach()), 3.0)
        self.assertAlmostEqual(float(endpoint.detach()), 7.0)
        self.assertAlmostEqual(float(combined.detach()), 3.7, places=6)
        combined.backward()
        self.assertGreater(float(chamfer[-1].grad), float(chamfer[0].grad))
        self.assertGreater(float(ncc[-1].grad), float(ncc[0].grad))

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
