import unittest

import numpy as np
import torch

from ModifiedPINC4D import (
    TimeConditionedPINC,
    conservation_flux_loss,
    frame_pinc_loss,
    interpolate_pointode_velocity,
    spatial_gradient,
    temporal_physics_loss,
)


class StaticSphereField(torch.nn.Module):
    def forward(self, inputs, return_grad=True, return_auggrad=True):
        sdf = 0.5 ** 2 - torch.sum(inputs[:, :3] ** 2, dim=-1)
        return {"SDF_pred": sdf, "grad_pred": None, "auggrad_pred": None}


class ModifiedPINC4DTests(unittest.TestCase):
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
