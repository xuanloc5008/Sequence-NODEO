import unittest

import numpy as np
import torch
from scipy import ndimage

from PhysGaussianMyocardium import (
    DynamicMyocardiumGaussians,
    conservation_flux_loss,
    gaussian_advection_loss,
    gaussian_conservation_flux_loss,
    initialize_material_gaussians,
    interpolate_pointode_velocity,
    reconstruction_loss,
)
from ReconstructMyocardiumPhysGaussian import build_parser, sample_mask_observations


def simple_model(frame_count=2):
    centers = np.zeros((frame_count, 2, 3), dtype=np.float32)
    centers[:, 0, 0] = -0.2
    centers[:, 1, 0] = 0.2
    covariance = np.broadcast_to(
        np.eye(3, dtype=np.float32) * 0.04,
        (frame_count, 2, 3, 3),
    ).copy()
    return DynamicMyocardiumGaussians(centers, covariance, anchor_index=0)


class PhysGaussianMyocardiumTests(unittest.TestCase):
    def test_4090_defaults_have_one_hour_limit(self):
        config = build_parser().parse_args([
            "--sequence_npz", "sequence.npz",
            "--result_dir", "result",
            "--output_dir", "output",
        ])
        self.assertEqual(config.epochs, 5000)
        self.assertEqual(config.max_runtime_minutes, 60.0)
        self.assertEqual(config.num_gaussians, 1024)
        self.assertEqual(config.reconstruction_points, 4096)
        self.assertEqual(config.physics_points, 2048)

    def test_density_is_highest_near_gaussian_centers(self):
        model = simple_model()
        points = torch.tensor([[-0.2, 0.0, 0.0], [0.0, 0.9, 0.9]])
        density, gradient = model.density_and_gradient(points, 0)
        self.assertGreater(float(density[0].detach()), float(density[1].detach()))
        self.assertEqual(tuple(gradient.shape), (2, 3))

    def test_ed_anchor_cannot_move_or_rescale(self):
        model = simple_model()
        with torch.no_grad():
            model.center_parameters.fill_(2.0)
            model.scale_parameters.fill_(2.0)
        torch.testing.assert_close(model.centers()[0], model.baseline_centers[0])
        torch.testing.assert_close(
            model.covariances()[0], model.baseline_covariances[0]
        )
        self.assertFalse(torch.allclose(model.centers()[1], model.baseline_centers[1]))

    def test_pointode_translation_initializes_persistent_gaussians(self):
        rng = np.random.default_rng(4)
        source = rng.uniform(-0.8, 0.8, size=(40, 3)).astype(np.float32)
        shift = np.asarray([0.1, -0.05, 0.02], dtype=np.float32)
        states = np.stack([source, source + shift])
        mask = np.zeros((8, 8, 4), dtype=bool)
        mask[2:6, 2:6, 1:3] = True
        centers, covariance = initialize_material_gaussians(
            mask, states, ed_index=0, num_gaussians=16, neighbors=8
        )
        np.testing.assert_allclose(
            centers[1] - centers[0],
            np.broadcast_to(shift, centers[0].shape),
            atol=1e-5,
        )
        self.assertEqual(covariance.shape, (2, 16, 3, 3))
        self.assertTrue(np.all(np.linalg.eigvalsh(covariance) > 0))

    def test_reference_motion_has_zero_advection_loss(self):
        model = simple_model(frame_count=3)
        result = gaussian_advection_loss(model, [0.0, 1.0, 2.0])
        self.assertAlmostEqual(float(result["total"].detach()), 0.0, places=7)

    def test_conservation_flux_formula_matches_expected_residual(self):
        result = conservation_flux_loss(
            torch.tensor([1.0, 1.2]),
            torch.tensor([0.2, 0.2]),
            torch.tensor([0.0, 1.0]),
            anchor_index=0,
            eta=1.0,
        )
        self.assertAlmostEqual(float(result["continuity_residual"]), 0.0, places=6)
        self.assertAlmostEqual(float(result["flux_residual"]), 0.2, places=6)
        self.assertAlmostEqual(float(result["anchor_volume_residual"][1]), 0.2, places=6)
        self.assertAlmostEqual(float(result["total"]), 0.06, places=6)

    def test_mask_sampler_concentrates_negatives_around_boundary(self):
        mask = np.zeros((20, 20, 5), dtype=bool)
        mask[7:13, 7:13, 2] = True
        points, targets = sample_mask_observations(
            mask,
            400,
            np.random.default_rng(9),
            hard_negative_fraction=1.0,
            boundary_band_voxels=2,
        )
        scale = np.asarray(mask.shape, dtype=np.float32) - 1.0
        voxels = np.rint((points + 1.0) * scale / 2.0).astype(int)
        negative_voxels = voxels[targets == 0]
        band = ndimage.binary_dilation(mask, iterations=2) & ~mask
        self.assertTrue(np.all(band[tuple(negative_voxels.T)]))

    def test_static_gaussians_and_zero_velocity_have_zero_cf_loss(self):
        model = simple_model()
        rng = np.random.default_rng(3)
        points = torch.from_numpy(
            rng.uniform(-1.0, 1.0, size=(128, 3)).astype(np.float32)
        )
        result = gaussian_conservation_flux_loss(
            model,
            points,
            torch.zeros(2, len(points), 3),
            [0.0, 1.0],
            anchor_index=0,
        )
        self.assertAlmostEqual(float(result["total"].detach()), 0.0, places=7)

    def test_combined_losses_backpropagate_to_gaussian_parameters(self):
        model = simple_model()
        points = [torch.randn(32, 3), torch.randn(32, 3)]
        targets = [torch.randint(0, 2, (32,)).float() for _ in range(2)]
        reconstruction = reconstruction_loss(model, points, targets)
        advection = gaussian_advection_loss(model, [0.0, 1.0])
        total = reconstruction["total"] + advection["total"]
        total.backward()
        self.assertTrue(torch.isfinite(total))
        self.assertIsNotNone(model.center_parameters.grad)
        self.assertIsNotNone(model.scale_parameters.grad)
        self.assertIsNotNone(model.opacity_parameters.grad)

    def test_pointode_translation_interpolates_constant_velocity(self):
        rng = np.random.default_rng(2)
        source = rng.uniform(-1.0, 1.0, size=(40, 3)).astype(np.float32)
        shift = np.asarray([0.1, -0.2, 0.05], dtype=np.float32)
        states = np.stack([source, source + shift, source + 2.0 * shift])
        query = rng.uniform(-0.8, 0.8, size=(15, 3)).astype(np.float32)
        velocity = interpolate_pointode_velocity(
            states, [0.0, 1.0, 2.0], query, neighbors=4
        )
        np.testing.assert_allclose(
            velocity, np.broadcast_to(shift, velocity.shape), atol=1e-6
        )


if __name__ == "__main__":
    unittest.main()
