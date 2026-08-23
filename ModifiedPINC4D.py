"""Time-conditioned PINC losses for 4D myocardium reconstruction.

This module follows the variable-splitting construction used by the official
PINC implementation and adds only the terms defined in
``modified_pinc_reconstruction_method.pdf``: a time-conditioned implicit field,
finite-difference level-set advection, differentiable volume/flux, and the
Conservation-Flux loss.  The PointODE trajectory is treated as fixed data.
"""

from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn as nn


def spatial_gradient(outputs, inputs, create_graph=True):
    """Return derivatives of scalar ``outputs`` with respect to x, y, z only."""
    gradients = torch.autograd.grad(
        outputs=outputs,
        inputs=inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=create_graph,
        retain_graph=True,
        only_inputs=True,
    )[0]
    return gradients[..., :3]


def spatial_curl(vector, inputs):
    """Curl of a 3-vector field whose input is (x, y, z, t)."""
    d0 = spatial_gradient(vector[..., 0], inputs)
    d1 = spatial_gradient(vector[..., 1], inputs)
    d2 = spatial_gradient(vector[..., 2], inputs)
    return torch.stack(
        [d2[..., 1] - d1[..., 2],
         d0[..., 2] - d2[..., 0],
         d1[..., 0] - d0[..., 1]],
        dim=-1,
    )


def smooth_heaviside(values, epsilon=0.1):
    """Smooth H_epsilon with H>0 selecting the PINC interior (u > 0)."""
    return 0.5 + torch.atan(values / epsilon) / math.pi


def smooth_dirac(values, epsilon=0.1):
    """Derivative of :func:`smooth_heaviside`."""
    return epsilon / (math.pi * (epsilon * epsilon + values.square()))


def pinc_area_bump(values, epsilon=0.1):
    """Minimum-area bump function used by the official PINC implementation."""
    return 1.0 - torch.tanh(values / epsilon).square()


class TimeConditionedPINC(nn.Module):
    """PINC implicit network conditioned on normalized cardiac time.

    The seven outputs are the scalar field u, a three-component vector
    potential used to construct the hard p-Poisson auxiliary field G, and a
    second three-component field used by the curl-free regularizer.
    """

    def __init__(
            self,
            hidden_dims=(512, 512, 512, 512, 512, 512, 512, 512),
            skip_in=(4,),
            radius_init=1.0,
            beta=100.0,
            p=float("inf")):
        super().__init__()
        input_dim = 4
        dimensions = [input_dim] + list(hidden_dims) + [7]
        self.skip_in = tuple(int(value) for value in skip_in)
        invalid_skips = [
            value for value in self.skip_in
            if value < 1 or value > len(hidden_dims)
        ]
        if invalid_skips:
            raise ValueError(
                "skip_in values must index hidden layers 1..%d, got %s"
                % (len(hidden_dims), invalid_skips)
            )
        self.p = float(p)
        self.num_layers = len(dimensions)

        for layer in range(self.num_layers - 1):
            output_dim = dimensions[layer + 1]
            if layer + 1 in self.skip_in:
                output_dim -= input_dim
            linear = nn.Linear(dimensions[layer], output_dim)
            if layer == self.num_layers - 2:
                nn.init.normal_(
                    linear.weight,
                    mean=np.sqrt(np.pi) / np.sqrt(dimensions[layer]),
                    std=1.0e-5,
                )
                nn.init.constant_(linear.bias, -0.1 * radius_init)
            else:
                nn.init.constant_(linear.bias, 0.0)
                nn.init.normal_(
                    linear.weight, 0.0, np.sqrt(2.0) / np.sqrt(output_dim)
                )
            setattr(self, "lin%d" % layer, linear)
        self.activation = nn.Softplus(beta=beta) if beta > 0 else nn.ReLU()

    def forward(self, inputs, return_grad=True, return_auggrad=True):
        output = inputs
        for layer in range(self.num_layers - 1):
            if layer in self.skip_in:
                output = torch.cat([output, inputs], dim=-1) / np.sqrt(2.0)
            output = getattr(self, "lin%d" % layer)(output)
            if layer < self.num_layers - 2:
                output = self.activation(output)

        sdf = output[..., 0]
        auxiliary_gradient = None
        augmented_gradient = None

        if return_grad:
            # This is the official PINC vector-potential construction:
            # curl(Psi) - x/3 has divergence -1 by construction.
            potential = output[..., 1:4]
            curl_potential = spatial_curl(potential, inputs)
            hard_field = curl_potential - inputs[..., :3] / 3.0
            norm = torch.linalg.vector_norm(hard_field, dim=-1, keepdim=True)
            if math.isinf(self.p):
                exponent = 1.0
            else:
                exponent = (self.p - 2.0) / (self.p - 1.0)
            auxiliary_gradient = hard_field / (norm.pow(exponent) + 1.0e-10)

        if return_auggrad:
            raw_augmented = output[..., 4:7]
            norm = torch.linalg.vector_norm(raw_augmented, dim=-1, keepdim=True)
            augmented_gradient = raw_augmented / (torch.relu(norm - 1.0) + 1.0)

        return {
            "SDF_pred": sdf,
            "grad_pred": auxiliary_gradient,
            "auggrad_pred": augmented_gradient,
        }


@dataclass
class PINCLossWeights:
    """Weights matching the four regularizers exposed by official PINC."""

    gradient: float = 0.1
    auxiliary_matching: float = 0.0001
    curl: float = 0.0005
    area: float = 0.1


def append_time(points, time_value):
    time_column = torch.full(
        (points.shape[0], 1),
        float(time_value),
        dtype=points.dtype,
        device=points.device,
    )
    return torch.cat([points, time_column], dim=-1).requires_grad_(True)


def _weighted_pair_mean(surface_values, collocation_values):
    count = surface_values.numel() + collocation_values.numel()
    return (surface_values.sum() + collocation_values.sum()) / max(count, 1)


def frame_pinc_loss(
        model,
        surface_points,
        collocation_points,
        time_value,
        weights=None,
        epsilon=0.1):
    """Inherited PINC geometry loss for one cardiac frame."""
    if weights is None:
        weights = PINCLossWeights()
    surface_input = append_time(surface_points, time_value)
    collocation_input = append_time(collocation_points, time_value)
    surface_output = model(surface_input)
    collocation_output = model(collocation_input)

    surface_sdf = surface_output["SDF_pred"]
    collocation_sdf = collocation_output["SDF_pred"]
    surface_sdf_gradient = spatial_gradient(surface_sdf, surface_input)
    collocation_sdf_gradient = spatial_gradient(collocation_sdf, collocation_input)

    surface_fit = surface_sdf.abs().mean()
    surface_gradient_error = torch.sum(
        (surface_sdf_gradient - surface_output["grad_pred"]) ** 2, dim=-1
    )
    collocation_gradient_error = torch.sum(
        (collocation_sdf_gradient - collocation_output["grad_pred"]) ** 2, dim=-1
    )
    gradient_consistency = _weighted_pair_mean(
        surface_gradient_error, collocation_gradient_error
    )

    surface_matching_error = torch.sum(
        (surface_output["auggrad_pred"] - surface_output["grad_pred"]) ** 2,
        dim=-1,
    )
    collocation_matching_error = torch.sum(
        (collocation_output["auggrad_pred"] - collocation_output["grad_pred"]) ** 2,
        dim=-1,
    )
    auxiliary_matching = _weighted_pair_mean(
        surface_matching_error, collocation_matching_error
    )

    surface_curl = spatial_curl(surface_output["auggrad_pred"], surface_input)
    collocation_curl = spatial_curl(
        collocation_output["auggrad_pred"], collocation_input
    )
    curl_loss = _weighted_pair_mean(
        torch.sum(surface_curl ** 2, dim=-1),
        torch.sum(collocation_curl ** 2, dim=-1),
    )

    surface_area_density = pinc_area_bump(surface_sdf, epsilon) * torch.linalg.vector_norm(
        surface_sdf_gradient, dim=-1
    )
    collocation_area_density = pinc_area_bump(
        collocation_sdf, epsilon
    ) * torch.linalg.vector_norm(collocation_sdf_gradient, dim=-1)
    area_loss = _weighted_pair_mean(surface_area_density, collocation_area_density)

    total = (
        surface_fit
        + weights.gradient * gradient_consistency
        + weights.auxiliary_matching * auxiliary_matching
        + weights.curl * curl_loss
        + weights.area * area_loss
    )
    return {
        "total": total,
        "surface": surface_fit,
        "gradient": gradient_consistency,
        "auxiliary_matching": auxiliary_matching,
        "curl": curl_loss,
        "area": area_loss,
    }


def conservation_flux_loss(
        volumes,
        fluxes,
        frame_times,
        ed_index,
        eta=1.0,
        epsilon=1.0e-8,
        reference_volume=None):
    """Proposal Conservation-Flux loss evaluated between adjacent frames."""
    volumes = torch.stack(list(volumes)) if not torch.is_tensor(volumes) else volumes
    fluxes = torch.stack(list(fluxes)) if not torch.is_tensor(fluxes) else fluxes
    frame_times = torch.as_tensor(
        frame_times, dtype=volumes.dtype, device=volumes.device
    )
    if reference_volume is None:
        reference_volume = volumes[int(ed_index)]
    else:
        reference_volume = torch.as_tensor(
            reference_volume, dtype=volumes.dtype, device=volumes.device
        )
    delta_time = frame_times[1:] - frame_times[:-1]
    midpoint_flux = 0.5 * (fluxes[:-1] + fluxes[1:])
    denominator = reference_volume + epsilon
    continuity_residual = (
        volumes[1:] - volumes[:-1] - delta_time * midpoint_flux
    ) / denominator
    flux_residual = delta_time * midpoint_flux / denominator
    loss = torch.mean(continuity_residual.square() + eta * flux_residual.square())
    return {
        "total": loss,
        "continuity_residual": continuity_residual,
        "flux_residual": flux_residual,
        "midpoint_flux": midpoint_flux,
        "reference_volume": reference_volume,
    }


def temporal_physics_loss(
        model,
        quadrature_points,
        frame_times,
        fixed_velocities,
        ed_index,
        epsilon=0.1,
        eta=1.0,
        domain_volume=8.0,
        reference_volume=None):
    """Finite-difference advection plus differentiable volume and flux.

    ``fixed_velocities`` has shape (T, M, 3) and must be precomputed from the
    frozen PointODE trajectory.  It is never optimized by this function.
    """
    frame_times = torch.as_tensor(
        frame_times, dtype=quadrature_points.dtype, device=quadrature_points.device
    )
    fixed_velocities = torch.as_tensor(
        fixed_velocities,
        dtype=quadrature_points.dtype,
        device=quadrature_points.device,
    ).detach()
    if fixed_velocities.shape != (
            len(frame_times), quadrature_points.shape[0], 3):
        raise ValueError(
            "fixed_velocities must have shape (T, M, 3), got %s"
            % (tuple(fixed_velocities.shape),)
        )

    integration_weight = float(domain_volume) / float(quadrature_points.shape[0])
    sdfs = []
    gradients = []
    volumes = []
    fluxes = []
    for frame_index, time_value in enumerate(frame_times):
        inputs = append_time(quadrature_points, time_value)
        sdf = model(inputs, return_grad=False, return_auggrad=False)["SDF_pred"]
        gradient = spatial_gradient(sdf, inputs)
        sdfs.append(sdf)
        gradients.append(gradient)
        volumes.append(
            integration_weight * smooth_heaviside(sdf, epsilon).sum()
        )
        velocity_dot_gradient = torch.sum(
            fixed_velocities[frame_index] * gradient, dim=-1
        )
        fluxes.append(
            -integration_weight
            * torch.sum(smooth_dirac(sdf, epsilon) * velocity_dot_gradient)
        )

    advection_terms = []
    for frame_index in range(len(frame_times) - 1):
        delta_time = frame_times[frame_index + 1] - frame_times[frame_index]
        residual = (
            (sdfs[frame_index + 1] - sdfs[frame_index]) / delta_time
            + torch.sum(
                fixed_velocities[frame_index] * gradients[frame_index], dim=-1
            )
        )
        advection_terms.append(
            integration_weight
            * torch.sum(
                smooth_dirac(sdfs[frame_index], epsilon) * residual.square()
            )
        )
    advection = torch.stack(advection_terms).mean()
    cf = conservation_flux_loss(
        volumes,
        fluxes,
        frame_times,
        ed_index=ed_index,
        eta=eta,
        reference_volume=reference_volume,
    )
    return {
        "advection": advection,
        "conservation_flux": cf["total"],
        "volumes": torch.stack(volumes),
        "fluxes": torch.stack(fluxes),
        "continuity_residual": cf["continuity_residual"],
        "flux_residual": cf["flux_residual"],
        "reference_volume": cf["reference_volume"],
    }


def interpolate_pointode_velocity(
        states,
        frame_times,
        query_points,
        neighbors=8,
        max_support_points=16384):
    """Interpolate a frozen Eulerian velocity field from PointODE particles.

    This preprocessing step is deliberately NumPy/SciPy based: it produces a
    constant tensor before PINC optimization, so gradients cannot flow into the
    upstream PointODE trajectory.
    """
    from scipy.spatial import cKDTree

    states = np.asarray(states, dtype=np.float32)
    frame_times = np.asarray(frame_times, dtype=np.float32)
    query_points = np.asarray(query_points, dtype=np.float32)
    if states.ndim != 3 or states.shape[-1] != 3:
        raise ValueError("states must have shape (T, N, 3)")
    if states.shape[0] != frame_times.shape[0]:
        raise ValueError("states and frame_times must contain the same T")
    if np.any(np.diff(frame_times) <= 0):
        raise ValueError("frame_times must be strictly increasing")

    interval_velocity = (
        states[1:] - states[:-1]
    ) / np.diff(frame_times)[:, None, None]
    particle_velocity = np.empty_like(states)
    particle_velocity[0] = interval_velocity[0]
    particle_velocity[-1] = interval_velocity[-1]
    if states.shape[0] > 2:
        particle_velocity[1:-1] = (
            states[2:] - states[:-2]
        ) / (frame_times[2:] - frame_times[:-2])[:, None, None]
    if states.shape[1] > max_support_points:
        indices = np.linspace(
            0, states.shape[1] - 1, max_support_points, dtype=np.int64
        )
        states = states[:, indices]
        particle_velocity = particle_velocity[:, indices]

    output = np.empty(
        (states.shape[0], query_points.shape[0], 3), dtype=np.float32
    )
    neighbor_count = max(1, min(int(neighbors), states.shape[1]))
    for frame_index in range(states.shape[0]):
        tree = cKDTree(states[frame_index])
        distances, indices = tree.query(query_points, k=neighbor_count)
        if neighbor_count == 1:
            distances = distances[:, None]
            indices = indices[:, None]
        weights = 1.0 / np.maximum(distances, 1.0e-6)
        weights /= np.sum(weights, axis=1, keepdims=True)
        output[frame_index] = np.sum(
            particle_velocity[frame_index][indices] * weights[..., None], axis=1
        )
    return output
