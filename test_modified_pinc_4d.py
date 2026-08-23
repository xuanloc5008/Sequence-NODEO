import unittest

import numpy as np
import torch

from ModifiedPINC4D import (
    TimeConditionedPINC,
    conservation_flux_loss,
    frame_pinc_loss,
    interpolate_pointode_velocity,
    pinc_area_bump,
    spatial_gradient,
    temporal_physics_loss,
)
from ReconstructMyocardiumPINC4D import (
    build_parser,
    estimate_local_sigmas,
    sample_collocation,
)


class StaticSphereField(torch.nn.Module):
    def forward(self, inputs, return_grad=True, return_auggrad=True):
        sdf = 0.5 ** 2 - torch.sum(inputs[:, :3] ** 2, dim=-1)
        return {"SDF_pred": sdf, "grad_pred": None, "auggrad_pred": None}


class ModifiedPINC4DTests(unittest.TestCase):
    def test_defaults_match_official_pinc_setup(self):
        config = build_parser().parse_args([
            "--sequence_npz", "sequence.npz",
            "--result_dir", "result",
            "--output_dir", "output",
        ])
        self.assertEqual(config.hidden_dims, [512] * 8)
        self.assertEqual(config.skip_in, [4])
        self.assertTrue(np.isinf(config.p))
        self.assertEqual(config.surface_batch, 16384)
        self.assertEqual(config.epochs, 100000)
        self.assertEqual(config.local_neighbors, 50)
        self.assertAlmostEqual(config.global_sigma, 1.1)
        self.assertEqual(config.lr_interval, 2000)
        self.assertAlmostEqual(config.lr_factor, 0.99)
        self.assertEqual(config.seed, 1234)

    def test_area_bump_matches_official_pinc_function(self):
        values = torch.tensor([-0.2, 0.0, 0.3])
        expected = 1.0 - torch.tanh(values / 0.1).square()
        torch.testing.assert_close(pinc_area_bump(values, 0.1), expected)

    def test_sampler_uses_per_point_neighbor_sigma_and_global_domain(self):
        points = np.stack([
            np.linspace(-0.5, 0.5, 60),
            np.zeros(60),
            np.zeros(60),
        ], axis=-1).astype(np.float32)
        sigmas = estimate_local_sigmas(points, neighbors=50)
        self.assertEqual(sigmas.shape, (60,))
        self.assertTrue(np.all(sigmas > 0))
        rng = np.random.default_rng(3)
        collocation = sample_collocation(
            points[:16], sigmas[:16], 1.1, 0.125, rng
        )
        self.assertEqual(collocation.shape, (18, 3))
        self.assertTrue(np.all(collocation[-2:] >= -1.1))
        self.assertTrue(np.all(collocation[-2:] <= 1.1))

    def test_network_has_time_conditioned_sdf_and_auxiliary_fields(self):
        model = TimeConditionedPINC(hidden_dims=(16, 16), skip_in=(), p=4)
        inputs = torch.randn(9, 4, requires_grad=True)
        output = model(inputs)
        self.assertEqual(output["SDF_pred"].shape, (9,))
        self.assertEqual(output["grad_pred"].shape, (9, 3))
        self.assertEqual(output["auggrad_pred"].shape, (9, 3))

    def test_hard_p_poisson_field_has_unit_negative_divergence(self):
        p = 4.0
        model = TimeConditionedPINC(hidden_dims=(12, 12), skip_in=(), p=p)
        inputs = torch.randn(7, 4, requires_grad=True)
        gradient_field = model(inputs)["grad_pred"]
        p_flux = (
            torch.linalg.vector_norm(gradient_field, dim=-1, keepdim=True)
            .pow(p - 2.0)
            * gradient_field
        )
        divergence = torch.zeros(inputs.shape[0])
        for axis in range(3):
            divergence = divergence + spatial_gradient(
                p_flux[:, axis], inputs
            )[:, axis]
        torch.testing.assert_close(-divergence, torch.ones_like(divergence), atol=2e-4, rtol=2e-4)

    def test_frame_pinc_loss_backpropagates(self):
        model = TimeConditionedPINC(hidden_dims=(12, 12), skip_in=())
        loss = frame_pinc_loss(
            model,
            torch.randn(8, 3),
            torch.randn(12, 3),
            time_value=0.25,
        )["total"]
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))

    def test_conservation_flux_residual_matches_proposal_formula(self):
        result = conservation_flux_loss(
            torch.tensor([1.0, 1.2]),
            torch.tensor([0.2, 0.2]),
            torch.tensor([0.0, 1.0]),
            ed_index=0,
            eta=1.0,
        )
        self.assertAlmostEqual(float(result["continuity_residual"]), 0.0, places=6)
        self.assertAlmostEqual(float(result["flux_residual"]), 0.2, places=6)
        self.assertAlmostEqual(float(result["total"]), 0.04, places=6)

    def test_zero_velocity_static_surface_has_zero_physics_losses(self):
        model = StaticSphereField()
        rng = np.random.default_rng(4)
        points = torch.from_numpy(
            rng.uniform(-1.0, 1.0, size=(256, 3)).astype(np.float32)
        )
        velocity = torch.zeros(2, len(points), 3)
        result = temporal_physics_loss(
            model,
            points,
            frame_times=[0.0, 1.0],
            fixed_velocities=velocity,
            ed_index=0,
        )
        self.assertAlmostEqual(float(result["advection"].detach()), 0.0, places=7)
        self.assertAlmostEqual(
            float(result["conservation_flux"].detach()), 0.0, places=7
        )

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
