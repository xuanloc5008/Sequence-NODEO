"""Patient-specific physics-constrained Gaussian representation of 4D MYO.

The representation follows the material-particle view of PhysGaussian: every
Gaussian has a persistent material identity, a moving center, and an
anisotropic covariance.  PointODE supplies the frozen reference motion.  This
module deliberately uses volumetric occupancy instead of camera/RGB rendering
because the observations are 3D myocardium masks.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def normalized_coordinates(indices, shape):
    """Map voxel indices to the PointODE coordinate cube ``[-1, 1]^3``."""
    indices = np.asarray(indices, dtype=np.float32)
    scale = np.maximum(np.asarray(shape, dtype=np.float32) - 1.0, 1.0)
    return indices * (2.0 / scale) - 1.0


def interpolate_pointode_velocity(
        states,
        frame_times,
        query_points,
        neighbors=8,
        max_support_points=16384):
    """Interpolate a frozen Eulerian velocity field from PointODE particles."""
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
        distances, indices = cKDTree(states[frame_index]).query(
            query_points, k=neighbor_count
        )
        if neighbor_count == 1:
            distances = distances[:, None]
            indices = indices[:, None]
        weights = 1.0 / np.maximum(distances, 1.0e-6)
        weights /= np.sum(weights, axis=1, keepdims=True)
        output[frame_index] = np.sum(
            particle_velocity[frame_index][indices] * weights[..., None], axis=1
        )
    return output


def initialize_material_gaussians(
        ed_mask,
        states,
        ed_index,
        num_gaussians=1024,
        source_sample_labels=None,
        myo_label=2,
        scale_voxels=0.9,
        neighbors=12,
        deformation_regularization=0.25,
        minimum_stretch=0.65,
        maximum_stretch=1.5,
        seed=1234):
    """Fill ED MYO with persistent Gaussians and follow PointODE locally.

    Centers are sampled from all positive ED voxels, so the myocardium volume
    is filled rather than represented only by a surface shell.  Local affine
    maps estimated from neighboring PointODE particles provide the reference
    covariance evolution ``A_t = F_t A_0 F_t^T`` used by PhysGaussian.
    """
    from scipy.spatial import cKDTree

    ed_mask = np.asarray(ed_mask, dtype=bool)
    states = np.asarray(states, dtype=np.float32)
    if ed_mask.ndim != 3:
        raise ValueError("ED myocardium mask must be 3D")
    voxels = np.argwhere(ed_mask)
    if voxels.shape[0] == 0:
        raise ValueError("ED myocardium mask is empty")
    count = min(int(num_gaussians), voxels.shape[0])
    rng = np.random.default_rng(seed)
    selected = rng.choice(voxels.shape[0], size=count, replace=False)
    centers_ed = normalized_coordinates(voxels[selected], ed_mask.shape)

    support = np.arange(states.shape[1], dtype=np.int64)
    if source_sample_labels is not None:
        labels = np.asarray(source_sample_labels).reshape(-1)
        if labels.shape[0] == states.shape[1]:
            myo_support = np.flatnonzero(labels == int(myo_label))
            if myo_support.size >= 4:
                support = myo_support
    reference_particles = states[int(ed_index), support]
    neighbor_count = max(1, min(int(neighbors), support.size))
    distances, local_indices = cKDTree(reference_particles).query(
        centers_ed, k=neighbor_count
    )
    if neighbor_count == 1:
        distances = distances[:, None]
        local_indices = local_indices[:, None]
    particle_indices = support[local_indices]
    weights = 1.0 / np.maximum(distances, 1.0e-5)
    weights /= np.sum(weights, axis=1, keepdims=True)

    reference_neighborhood = states[int(ed_index), particle_indices]
    baseline_centers = []
    for frame_index in range(states.shape[0]):
        displacement = (
            states[frame_index, particle_indices] - reference_neighborhood
        )
        baseline_centers.append(
            centers_ed + np.sum(weights[..., None] * displacement, axis=1)
        )
    baseline_centers = np.asarray(baseline_centers, dtype=np.float32)

    voxel_steps = 2.0 / np.maximum(
        np.asarray(ed_mask.shape, dtype=np.float32) - 1.0, 1.0
    )
    base_scales = np.maximum(voxel_steps * float(scale_voxels), 1.0e-3)
    base_covariance = np.diag(np.square(base_scales)).astype(np.float32)
    baseline_covariances = np.empty(
        (states.shape[0], count, 3, 3), dtype=np.float32
    )
    baseline_covariances[int(ed_index)] = base_covariance

    sqrt_weights = np.sqrt(weights)[..., None]
    x_mean = np.sum(weights[..., None] * reference_neighborhood, axis=1)
    x_centered = (reference_neighborhood - x_mean[:, None]) * sqrt_weights
    identity = np.eye(3, dtype=np.float32)
    min_eigenvalue = float(np.min(base_scales) ** 2 * 0.05)
    max_eigenvalue = float(np.max(base_scales) ** 2 * 25.0)
    for frame_index in range(states.shape[0]):
        if frame_index == int(ed_index):
            continue
        current = states[frame_index, particle_indices]
        y_mean = np.sum(weights[..., None] * current, axis=1)
        y_centered = (current - y_mean[:, None]) * sqrt_weights
        for gaussian_index in range(count):
            try:
                x_local = x_centered[gaussian_index]
                y_local = y_centered[gaussian_index]
                normal = x_local.T @ x_local
                normal_scale = max(float(np.trace(normal) / 3.0), 1.0e-6)
                regularization = float(deformation_regularization) * normal_scale
                # Ridge toward the identity map preserves motion along a SAX
                # axis that is weakly observed by the local point neighborhood.
                affine_rows = np.linalg.solve(
                    normal + regularization * identity,
                    x_local.T @ y_local + regularization * identity,
                )
                deformation = affine_rows.T.astype(np.float32)
                if not np.all(np.isfinite(deformation)):
                    deformation = identity
            except np.linalg.LinAlgError:
                deformation = identity
            try:
                left, stretches, right = np.linalg.svd(deformation)
                stretches = np.clip(
                    stretches, float(minimum_stretch), float(maximum_stretch)
                )
                deformation = left @ np.diag(stretches) @ right
            except np.linalg.LinAlgError:
                deformation = identity
            covariance = deformation @ base_covariance @ deformation.T
            covariance = 0.5 * (covariance + covariance.T)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            eigenvalues = np.clip(eigenvalues, min_eigenvalue, max_eigenvalue)
            baseline_covariances[frame_index, gaussian_index] = (
                eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
            ).astype(np.float32)
    return baseline_centers, baseline_covariances


class DynamicMyocardiumGaussians(nn.Module):
    """Explicit 4D material Gaussians corrected around PointODE motion."""

    def __init__(
            self,
            baseline_centers,
            baseline_covariances,
            anchor_index,
            max_center_offset=0.25,
            max_log_scale=0.7):
        super().__init__()
        centers = torch.as_tensor(baseline_centers, dtype=torch.float32)
        covariances = torch.as_tensor(
            baseline_covariances, dtype=torch.float32
        )
        if covariances.shape != centers.shape[:2] + (3, 3):
            raise ValueError("baseline covariance shape does not match centers")
        self.register_buffer("baseline_centers", centers)
        self.register_buffer("baseline_covariances", covariances)
        trainable = torch.ones((centers.shape[0], 1, 1), dtype=torch.float32)
        trainable[int(anchor_index)] = 0.0
        self.register_buffer("trainable_frame", trainable)
        self.center_parameters = nn.Parameter(torch.zeros_like(centers))
        self.scale_parameters = nn.Parameter(torch.zeros_like(centers))
        # One opacity per persistent material Gaussian, shared by every frame.
        # The factor two makes the neutral initialization exactly one.
        self.opacity_parameters = nn.Parameter(torch.zeros(centers.shape[1]))
        self.max_center_offset = float(max_center_offset)
        self.max_log_scale = float(max_log_scale)

    @property
    def frame_count(self):
        return int(self.baseline_centers.shape[0])

    @property
    def gaussian_count(self):
        return int(self.baseline_centers.shape[1])

    def centers(self):
        offsets = self.max_center_offset * torch.tanh(self.center_parameters)
        return self.baseline_centers + self.trainable_frame * offsets

    def log_scale_offsets(self):
        offsets = self.max_log_scale * torch.tanh(self.scale_parameters)
        return self.trainable_frame * offsets

    def covariances(self):
        scales = torch.exp(self.log_scale_offsets())
        return (
            scales[..., :, None]
            * self.baseline_covariances
            * scales[..., None, :]
        )

    def opacities(self):
        return 2.0 * torch.sigmoid(self.opacity_parameters)

    def density_and_gradient(self, points, frame_index, gaussian_chunk=256):
        """Evaluate the PhysGaussian opacity field and its spatial gradient."""
        centers = self.centers()[int(frame_index)]
        covariances = self.covariances()[int(frame_index)]
        opacities = self.opacities()
        density = torch.zeros(points.shape[0], dtype=points.dtype, device=points.device)
        gradient = torch.zeros(
            (points.shape[0], 3), dtype=points.dtype, device=points.device
        )
        for start in range(0, self.gaussian_count, int(gaussian_chunk)):
            stop = min(start + int(gaussian_chunk), self.gaussian_count)
            chunk_centers = centers[start:stop]
            precision = torch.linalg.inv(covariances[start:stop])
            difference = points[:, None, :] - chunk_centers[None, :, :]
            precision_difference = torch.einsum(
                "mni,nij->mnj", difference, precision
            )
            exponent = torch.sum(difference * precision_difference, dim=-1)
            weights = (
                torch.exp(-0.5 * exponent)
                * opacities[start:stop][None, :]
            )
            density = density + weights.sum(dim=1)
            gradient = gradient - torch.sum(
                weights[..., None] * precision_difference, dim=1
            )
        return density, gradient

    def density(self, points, frame_index, gaussian_chunk=256):
        return self.density_and_gradient(
            points, frame_index, gaussian_chunk=gaussian_chunk
        )[0]


def soft_dice_loss(probability, target, epsilon=1.0e-6):
    target = target.to(dtype=probability.dtype)
    intersection = torch.sum(probability * target)
    denominator = torch.sum(probability) + torch.sum(target)
    return 1.0 - (2.0 * intersection + epsilon) / (denominator + epsilon)


def reconstruction_loss(
        model,
        points_by_frame,
        targets_by_frame,
        density_threshold=0.5,
        temperature=0.1,
        gaussian_chunk=256,
        frame_weights=None):
    losses = []
    bce_values = []
    dice_values = []
    if frame_weights is None:
        frame_weights = [1.0] * len(points_by_frame)
    weights = torch.as_tensor(
        frame_weights,
        dtype=points_by_frame[0].dtype,
        device=points_by_frame[0].device,
    )
    for frame_index, (points, target) in enumerate(
            zip(points_by_frame, targets_by_frame)):
        density = model.density(
            points, frame_index, gaussian_chunk=gaussian_chunk
        )
        logits = (density - float(density_threshold)) / float(temperature)
        probability = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits, target.float())
        dice = soft_dice_loss(probability, target)
        losses.append(weights[frame_index] * (bce + dice))
        bce_values.append(bce)
        dice_values.append(dice)
    normalizer = torch.clamp(weights.sum(), min=1.0e-8)
    return {
        "total": torch.stack(losses).sum() / normalizer,
        "bce": torch.stack(bce_values).mean(),
        "dice": torch.stack(dice_values).mean(),
    }


def gaussian_advection_loss(model, frame_times, covariance_weight=0.1):
    """Keep learned center/covariance increments near frozen PointODE motion."""
    frame_times = torch.as_tensor(
        frame_times,
        dtype=model.baseline_centers.dtype,
        device=model.baseline_centers.device,
    )
    delta_time = frame_times[1:] - frame_times[:-1]
    centers = model.centers()
    center_velocity = (centers[1:] - centers[:-1]) / delta_time[:, None, None]
    baseline_velocity = (
        model.baseline_centers[1:] - model.baseline_centers[:-1]
    ) / delta_time[:, None, None]
    center_loss = torch.mean((center_velocity - baseline_velocity).square())

    covariance = model.covariances()
    covariance_rate = (
        covariance[1:] - covariance[:-1]
    ) / delta_time[:, None, None, None]
    baseline_rate = (
        model.baseline_covariances[1:] - model.baseline_covariances[:-1]
    ) / delta_time[:, None, None, None]
    covariance_scale = torch.mean(model.baseline_covariances.square()).detach()
    covariance_loss = torch.mean(
        (covariance_rate - baseline_rate).square()
    ) / (covariance_scale + 1.0e-8)
    return {
        "total": center_loss + float(covariance_weight) * covariance_loss,
        "center": center_loss,
        "covariance": covariance_loss,
    }


def conservation_flux_loss(
        volumes,
        fluxes,
        frame_times,
        anchor_index,
        eta=1.0,
        anchor_volume_weight=1.0,
        epsilon=1.0e-8):
    """Continuity residual plus zero-net-flux constraint for incompressible MYO."""
    volumes = torch.stack(list(volumes)) if not torch.is_tensor(volumes) else volumes
    fluxes = torch.stack(list(fluxes)) if not torch.is_tensor(fluxes) else fluxes
    frame_times = torch.as_tensor(
        frame_times, dtype=volumes.dtype, device=volumes.device
    )
    reference_volume = volumes[int(anchor_index)]
    delta_time = frame_times[1:] - frame_times[:-1]
    midpoint_flux = 0.5 * (fluxes[:-1] + fluxes[1:])
    denominator = reference_volume + float(epsilon)
    continuity_residual = (
        volumes[1:] - volumes[:-1] - delta_time * midpoint_flux
    ) / denominator
    flux_residual = delta_time * midpoint_flux / denominator
    anchor_volume_residual = (volumes - reference_volume) / denominator
    pairwise_loss = torch.mean(
        continuity_residual.square() + float(eta) * flux_residual.square()
    )
    total = (
        pairwise_loss
        + float(anchor_volume_weight) * torch.mean(anchor_volume_residual.square())
    )
    return {
        "total": total,
        "continuity_residual": continuity_residual,
        "flux_residual": flux_residual,
        "anchor_volume_residual": anchor_volume_residual,
        "midpoint_flux": midpoint_flux,
        "reference_volume": reference_volume,
    }


def gaussian_conservation_flux_loss(
        model,
        quadrature_points,
        fixed_velocities,
        frame_times,
        anchor_index,
        density_threshold=0.5,
        temperature=0.1,
        eta=1.0,
        anchor_volume_weight=1.0,
        domain_volume=8.0,
        gaussian_chunk=256):
    """Compute differentiable volume and closed-surface flux from Gaussians."""
    fixed_velocities = torch.as_tensor(
        fixed_velocities,
        dtype=quadrature_points.dtype,
        device=quadrature_points.device,
    ).detach()
    expected = (model.frame_count, quadrature_points.shape[0], 3)
    if tuple(fixed_velocities.shape) != expected:
        raise ValueError(
            "fixed_velocities must have shape %s, got %s"
            % (expected, tuple(fixed_velocities.shape))
        )
    integration_weight = float(domain_volume) / float(quadrature_points.shape[0])
    volumes = []
    fluxes = []
    for frame_index in range(model.frame_count):
        density, density_gradient = model.density_and_gradient(
            quadrature_points,
            frame_index,
            gaussian_chunk=gaussian_chunk,
        )
        occupancy = torch.sigmoid(
            (density - float(density_threshold)) / float(temperature)
        )
        surface_delta = occupancy * (1.0 - occupancy) / float(temperature)
        # s = threshold - density is negative inside MYO, hence
        # grad(s) = -grad(density) points out of the closed implicit region.
        outward_gradient = -density_gradient
        velocity_dot_normal_measure = torch.sum(
            fixed_velocities[frame_index] * outward_gradient, dim=-1
        )
        volumes.append(integration_weight * occupancy.sum())
        fluxes.append(
            integration_weight
            * torch.sum(surface_delta * velocity_dot_normal_measure)
        )
    cf = conservation_flux_loss(
        volumes,
        fluxes,
        frame_times,
        anchor_index=anchor_index,
        eta=eta,
        anchor_volume_weight=anchor_volume_weight,
    )
    return {
        "total": cf["total"],
        "volumes": torch.stack(volumes),
        "fluxes": torch.stack(fluxes),
        "continuity_residual": cf["continuity_residual"],
        "flux_residual": cf["flux_residual"],
        "anchor_volume_residual": cf["anchor_volume_residual"],
        "reference_volume": cf["reference_volume"],
    }


@dataclass
class GaussianLossWeights:
    reconstruction: float = 1.0
    advection: float = 1.0
    conservation_flux: float = 1.0
