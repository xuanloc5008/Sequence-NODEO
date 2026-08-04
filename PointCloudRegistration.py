"""Utilities and optimizer for sequential point-cloud NODEO registration."""

import itertools

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.spatial import cKDTree

from Loss import NCC
from NeuralODE import SequentialNeuralODE
from PointCloudNetwork import PointODEVelocityField


def normalized_grid(shape):
    axes = [np.linspace(-1.0, 1.0, int(size), dtype=np.float32) for size in shape]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(shape))


def voxel_grid(shape):
    return np.stack(np.meshgrid(
        *[np.arange(int(size), dtype=np.float32) for size in shape], indexing="ij"
    ), axis=-1).reshape(-1, len(shape))


def normalized_to_voxel(points, shape):
    points = np.asarray(points, dtype=np.float32)
    scale = np.maximum(np.asarray(shape, dtype=np.float32) - 1.0, 1.0)
    return (points + 1.0) * 0.5 * scale


def _frame_features(frame):
    frame = np.asarray(frame, dtype=np.float32)
    gradients = np.gradient(frame)
    magnitude = np.sqrt(sum(component.astype(np.float32) ** 2 for component in gradients))
    intensity_scale = max(float(np.std(frame)), 1e-6)
    gradient_scale = max(float(np.std(magnitude)), 1e-6)
    return np.stack([frame / intensity_scale, magnitude / gradient_scale], axis=-1).astype(np.float32)


def _inplane_class_boundary_masks(labels, class_labels):
    labels = np.asarray(labels)
    structure = np.ones((3, 3) + ((1,) if labels.ndim == 3 else ()), dtype=bool)
    boundaries = []
    for label in class_labels:
        mask = labels == int(label)
        eroded = ndimage.binary_erosion(mask, structure=structure, border_value=0)
        boundaries.append(np.logical_and(mask, np.logical_not(eroded)))
    return boundaries


def _weighted_quota_counts(total, weights):
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 1 or weights.size == 0 or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Boundary sampling weights must be non-negative with positive sum.")
    raw = int(total) * weights / weights.sum()
    counts = np.floor(raw).astype(np.int64)
    order = np.argsort(-(raw - counts))
    for index in order[:int(total) - int(counts.sum())]:
        counts[index] += 1
    return counts


def _sample_indices(
        frame, num_points, sampling, seed, required_mask=None,
        quota_masks=None, quota_fraction=0.0, quota_weights=None):
    total = int(np.prod(frame.shape))
    if sampling == "dense" or num_points is None or num_points <= 0 or num_points >= total:
        return np.arange(total, dtype=np.int64)
    num_points = min(int(num_points), total)
    rng = np.random.default_rng(seed)

    required = np.empty(0, dtype=np.int64)
    if required_mask is not None:
        required = np.flatnonzero(np.asarray(required_mask).reshape(-1))
        if required.size > num_points:
            required = np.sort(rng.choice(required, size=num_points, replace=False))

    available = np.ones(total, dtype=bool)
    available[required] = False
    quota = []
    if quota_masks:
        quota_fraction = float(np.clip(quota_fraction, 0.0, 1.0))
        quota_total = min(
            num_points - required.size,
            int(round(num_points * quota_fraction)),
        )
        weights = (
            np.ones(len(quota_masks), dtype=np.float64)
            if quota_weights is None else np.asarray(quota_weights, dtype=np.float64)
        )
        if weights.size != len(quota_masks):
            raise ValueError("Boundary sampling weights must match the boundary masks.")
        counts = _weighted_quota_counts(quota_total, weights)
        for mask, count in zip(quota_masks, counts):
            candidates = np.flatnonzero(
                np.logical_and(np.asarray(mask).reshape(-1), available)
            )
            count = min(int(count), int(candidates.size))
            if count > 0:
                chosen = rng.choice(candidates, size=count, replace=False)
                quota.append(chosen)
                available[chosen] = False
    quota = (
        np.concatenate(quota).astype(np.int64)
        if quota else np.empty(0, dtype=np.int64)
    )
    remaining = num_points - required.size - quota.size
    if remaining <= 0:
        return np.sort(np.concatenate([required, quota]).astype(np.int64))

    candidates = np.flatnonzero(available)
    if sampling == "uniform":
        sampled = rng.choice(candidates, size=remaining, replace=False)
    elif sampling == "gradient":
        features = _frame_features(frame)
        intensity = np.abs(features[..., 0]).reshape(-1)[candidates]
        gradient = np.abs(features[..., 1]).reshape(-1)[candidates]
        probability = 0.25 + intensity + 2.0 * gradient
        probability = probability / probability.sum()
        sampled = rng.choice(candidates, size=remaining, replace=False, p=probability)
    else:
        raise ValueError("sampling must be 'gradient', 'uniform', or 'dense'.")
    return np.sort(np.concatenate([required, quota, sampled]).astype(np.int64))


def frame_to_point_cloud(
        frame,
        num_points=1024,
        sampling="gradient",
        seed=0,
        labels=None,
        retain_label_points=False,
        class_boundary_sampling=False,
        class_boundary_labels=(1, 2, 3),
        class_boundary_fraction=0.75,
        class_boundary_weights=(1.0, 1.0, 1.0)):
    """Convert a cropped 2D/3D frame into coordinates plus intensity features."""
    frame = np.asarray(frame, dtype=np.float32)
    if frame.ndim not in (2, 3):
        raise ValueError("Expected a cropped 2D or 3D frame, got shape %s." % (frame.shape,))
    # Labels are carried for propagation, but do not influence registration
    # sampling unless explicitly requested.  This keeps the default objective
    # unsupervised, matching NODEO's use of labels only after optimization.
    required_mask = None
    if labels is not None and retain_label_points:
        required_mask = np.asarray(labels) > 0
    quota_masks = None
    if labels is not None and class_boundary_sampling:
        quota_masks = _inplane_class_boundary_masks(labels, class_boundary_labels)
    indices = _sample_indices(
        frame,
        num_points,
        sampling,
        seed,
        required_mask=required_mask,
        quota_masks=quota_masks,
        quota_fraction=class_boundary_fraction,
        quota_weights=class_boundary_weights,
    )
    coordinates = normalized_grid(frame.shape)[indices]
    features = _frame_features(frame).reshape(-1, 2)[indices]
    sampled_labels = None
    if labels is not None:
        sampled_labels = np.asarray(labels).reshape(-1)[indices].astype(np.int16)
    return {
        "points": coordinates.astype(np.float32),
        "features": features.astype(np.float32),
        "flat_indices": indices,
        "labels": sampled_labels,
    }


def frames_to_point_clouds(
        sequence,
        num_points=1024,
        sampling="gradient",
        seed=0,
        source_labels=None,
        retain_source_label_points=False,
        class_boundary_sampling=False,
        class_boundary_labels=(1, 2, 3),
        class_boundary_fraction=0.75,
        class_boundary_weights=(1.0, 1.0, 1.0)):
    clouds = []
    for frame_index, frame in enumerate(sequence):
        labels = source_labels if frame_index == 0 else None
        clouds.append(frame_to_point_cloud(
            frame,
            num_points=num_points,
            sampling=sampling,
            seed=seed + frame_index,
            labels=labels,
            retain_label_points=retain_source_label_points,
            class_boundary_sampling=class_boundary_sampling and frame_index == 0,
            class_boundary_labels=class_boundary_labels,
            class_boundary_fraction=class_boundary_fraction,
            class_boundary_weights=class_boundary_weights,
        ))
    return clouds


def feature_aware_chamfer(
        source_points,
        source_features,
        target_points,
        target_features,
        feature_weight=0.1,
        chunk_size=1024):
    """Symmetric Chamfer distance in coordinate/appearance product space."""
    chunk_size = max(1, int(chunk_size))

    def directional(points_a, features_a, points_b, features_b):
        minima = []
        for start in range(0, points_a.size(1), chunk_size):
            pa = points_a[:, start:start + chunk_size]
            fa = features_a[:, start:start + chunk_size]
            spatial = torch.cdist(pa, points_b) ** 2
            appearance = torch.cdist(fa, features_b) ** 2
            minima.append((spatial + feature_weight * appearance).min(dim=-1).values)
        return torch.cat(minima, dim=1).mean()

    return 0.5 * (
        directional(source_points, source_features, target_points, target_features)
        + directional(target_points, target_features, source_points, source_features)
    )


def graph_smoothness(states, neighbor_indices):
    displacement = states - states[0:1]
    neighbors = displacement[:, :, neighbor_indices, :]
    centers = displacement.unsqueeze(3)
    return torch.mean((neighbors - centers) ** 2)


def graph_rigidity(states, source_points, neighbor_indices):
    source_neighbors = source_points[:, neighbor_indices, :]
    source_edges = torch.linalg.vector_norm(source_neighbors - source_points.unsqueeze(2), dim=-1)
    current_neighbors = states[:, :, neighbor_indices, :]
    current_edges = torch.linalg.vector_norm(current_neighbors - states.unsqueeze(3), dim=-1)
    return torch.mean((current_edges - source_edges.unsqueeze(0)) ** 2)


def temporal_acceleration(states, frame_times):
    if states.size(0) < 3:
        return torch.zeros((), dtype=states.dtype, device=states.device)
    dt = frame_times[1:] - frame_times[:-1]
    view_shape = (-1,) + (1,) * (states.dim() - 1)
    velocity = (states[1:] - states[:-1]) / dt.view(view_shape)
    return torch.mean((velocity[1:] - velocity[:-1]) ** 2)


def _gaussian_kernel(spatial_dims, sigma, dtype, device):
    sigma = max(float(sigma), 0.0)
    if sigma <= 0:
        return torch.ones((1, 1) + (1,) * spatial_dims, dtype=dtype, device=device)
    radius = max(1, int(np.ceil(2.0 * sigma)))
    axis = torch.arange(-radius, radius + 1, dtype=dtype, device=device)
    axis = torch.exp(-0.5 * (axis / sigma) ** 2)
    axis = axis / axis.sum()
    meshes = torch.meshgrid(*([axis] * spatial_dims), indexing="ij")
    kernel = meshes[0]
    for mesh in meshes[1:]:
        kernel = kernel * mesh
    return kernel.view((1, 1) + tuple(kernel.shape))


def differentiable_point_splat_backward_grid(
        source_points, deformed_points, shape, sigma=1.5, eps=1e-6):
    """Splat sparse forward particles into a differentiable dense sampling grid.

    The value carried by each deformed particle is its normalized backward
    displacement ``source - deformed``. Trilinear splatting followed by
    normalized Gaussian convolution fills the complete 2D/3D crop.
    """
    if source_points.shape != deformed_points.shape:
        raise ValueError("source_points and deformed_points must have matching shapes.")
    if source_points.dim() != 3:
        raise ValueError("Expected point tensors with shape [B,N,D].")
    spatial_dims = source_points.size(-1)
    shape = tuple(int(value) for value in shape)
    if spatial_dims not in (2, 3) or len(shape) != spatial_dims:
        raise ValueError("Point dimension %d does not match shape %s." % (spatial_dims, shape))

    batch, point_count, _ = source_points.shape
    shape_tensor = torch.as_tensor(
        shape, dtype=source_points.dtype, device=source_points.device
    )
    voxel = (deformed_points + 1.0) * 0.5 * torch.clamp(shape_tensor - 1.0, min=1.0)
    base = torch.floor(voxel).to(torch.long)
    fraction = voxel - base.to(voxel.dtype)
    backward_displacement = source_points - deformed_points
    voxel_count = int(np.prod(shape))
    numerator = torch.zeros(
        (batch, spatial_dims, voxel_count),
        dtype=source_points.dtype,
        device=source_points.device,
    )
    density = torch.zeros(
        (batch, 1, voxel_count),
        dtype=source_points.dtype,
        device=source_points.device,
    )
    strides = []
    for axis in range(spatial_dims):
        strides.append(int(np.prod(shape[axis + 1:])) if axis + 1 < spatial_dims else 1)
    stride_tensor = torch.as_tensor(strides, dtype=torch.long, device=source_points.device)

    for corner in itertools.product((0, 1), repeat=spatial_dims):
        corner_tensor = torch.as_tensor(corner, dtype=torch.long, device=source_points.device)
        indices = base + corner_tensor
        valid = torch.ones((batch, point_count), dtype=torch.bool, device=source_points.device)
        weight = torch.ones(
            (batch, point_count), dtype=source_points.dtype, device=source_points.device
        )
        for axis, offset in enumerate(corner):
            valid = torch.logical_and(valid, indices[..., axis] >= 0)
            valid = torch.logical_and(valid, indices[..., axis] < shape[axis])
            weight = weight * (fraction[..., axis] if offset else 1.0 - fraction[..., axis])
        safe_indices = torch.stack([
            indices[..., axis].clamp(0, shape[axis] - 1)
            for axis in range(spatial_dims)
        ], dim=-1)
        flat_indices = torch.sum(safe_indices * stride_tensor, dim=-1)
        weight = weight * valid.to(weight.dtype)
        density.scatter_add_(2, flat_indices.unsqueeze(1), weight.unsqueeze(1))
        numerator.scatter_add_(
            2,
            flat_indices.unsqueeze(1).expand(-1, spatial_dims, -1),
            (weight.unsqueeze(-1) * backward_displacement).transpose(1, 2),
        )

    numerator = numerator.reshape((batch, spatial_dims) + shape)
    density = density.reshape((batch, 1) + shape)
    kernel = _gaussian_kernel(
        spatial_dims, sigma=sigma, dtype=source_points.dtype, device=source_points.device
    )
    padding = tuple(int(size // 2) for size in kernel.shape[2:])
    if spatial_dims == 2:
        smooth_density = F.conv2d(density, kernel, padding=padding)
        smooth_numerator = F.conv2d(
            numerator,
            kernel.repeat(spatial_dims, 1, 1, 1),
            padding=padding,
            groups=spatial_dims,
        )
    else:
        smooth_density = F.conv3d(density, kernel, padding=padding)
        smooth_numerator = F.conv3d(
            numerator,
            kernel.repeat(spatial_dims, 1, 1, 1, 1),
            padding=padding,
            groups=spatial_dims,
        )
    dense_displacement = smooth_numerator / torch.clamp(smooth_density, min=float(eps))
    dense_displacement = torch.where(
        smooth_density > float(eps),
        dense_displacement,
        torch.zeros_like(dense_displacement),
    )

    axes = [
        torch.linspace(-1.0, 1.0, size, dtype=source_points.dtype, device=source_points.device)
        for size in shape
    ]
    identity = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=0).unsqueeze(0)
    sampling_coordinates = torch.clamp(identity + dense_displacement, -1.0, 1.0)
    permutation = [0] + list(range(2, spatial_dims + 2)) + [1]
    return sampling_coordinates.permute(*permutation)[..., list(reversed(range(spatial_dims)))]


def warp_source_from_point_state(source_image, source_points, deformed_points, sigma=1.5):
    """Differentiably warp a dense source image from a sparse PointODE state."""
    spatial_shape = source_image.shape[2:]
    sampling_grid = differentiable_point_splat_backward_grid(
        source_points, deformed_points, spatial_shape, sigma=sigma
    )
    return F.grid_sample(
        source_image,
        sampling_grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )


def point_trajectory_to_gaussian_backward_field(
        source_points, deformed_points, shape, sigma=1.5, device=None):
    """Render the same Gaussian dense field used by the training image loss.

    The returned array is in voxel displacement units and is directly
    compatible with :func:`warp_with_backward_field`.
    """
    shape = tuple(int(value) for value in shape)
    if device is None:
        device = torch.device("cpu")
    else:
        device = torch.device(device)
    source_tensor = torch.as_tensor(
        source_points, dtype=torch.float32, device=device
    ).unsqueeze(0)
    deformed_tensor = torch.as_tensor(
        deformed_points, dtype=torch.float32, device=device
    ).unsqueeze(0)
    with torch.no_grad():
        sampling_grid = differentiable_point_splat_backward_grid(
            source_tensor,
            deformed_tensor,
            shape,
            sigma=sigma,
        )[0]
        # grid_sample stores coordinates in reversed spatial order.
        sampling_coordinates = sampling_grid[..., list(reversed(range(len(shape))))]
        axes = [
            torch.linspace(-1.0, 1.0, size, dtype=torch.float32, device=device)
            for size in shape
        ]
        identity = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
        normalized_displacement = sampling_coordinates - identity
        voxel_scale = 0.5 * torch.clamp(
            torch.as_tensor(shape, dtype=torch.float32, device=device) - 1.0,
            min=1.0,
        )
        field = normalized_displacement * voxel_scale
    return field.cpu().numpy().astype(np.float32)


def cardiac_roi_from_source_label(labels, dilation=8, soft_sigma=1.5):
    """Create a soft cardiac ROI from the known source label only."""
    labels = np.asarray(labels)
    if labels.ndim not in (2, 3):
        raise ValueError("Cardiac ROI expects a 2D or 3D source label.")
    mask = labels > 0
    if not np.any(mask):
        raise ValueError("The source label does not contain a cardiac foreground.")
    dilation = max(0, int(dilation))
    if dilation > 0:
        # ACDC has thick through-plane spacing, so dilate only in-plane.
        structure = np.ones((3, 3) + ((1,) if labels.ndim == 3 else ()), dtype=bool)
        mask = ndimage.binary_dilation(mask, structure=structure, iterations=dilation)
    roi = mask.astype(np.float32)
    soft_sigma = max(0.0, float(soft_sigma))
    if soft_sigma > 0.0:
        sigma = (soft_sigma, soft_sigma) + ((0.0,) if labels.ndim == 3 else ())
        roi = ndimage.gaussian_filter(roi, sigma=sigma, mode="nearest")
        roi /= max(float(roi.max()), 1e-6)
    return roi.astype(np.float32)


def cardiac_class_rois_from_source_label(
        labels, class_labels=(1, 2, 3), dilation=8, soft_sigma=1.5):
    """Build one independently normalized soft ED ROI for each cardiac class."""
    labels = np.asarray(labels)
    rois = []
    for label in class_labels:
        class_mask = (labels == int(label)).astype(np.int16)
        if not np.any(class_mask):
            raise ValueError("Source label class %d is empty." % int(label))
        rois.append(cardiac_roi_from_source_label(
            class_mask,
            dilation=dilation,
            soft_sigma=soft_sigma,
        ))
    return np.stack(rois, axis=0).astype(np.float32)


def dense_inplane_gradient_magnitude(image, eps=1e-6):
    """Differentiable gradient magnitude over the two in-plane axes."""
    if image.dim() not in (4, 5):
        raise ValueError("Expected dense 2D/3D image tensor [B,C,...].")
    components = []
    for axis in (2, 3):
        size = image.size(axis)
        if size <= 1:
            continue
        forward = image.narrow(axis, 1, size - 1)
        backward = image.narrow(axis, 0, size - 1)
        difference = forward - backward
        tail = difference.narrow(axis, size - 2, 1)
        components.append(torch.cat([difference, tail], dim=axis))
    if not components:
        return torch.zeros_like(image)
    squared = sum(component.square() for component in components)
    return torch.sqrt(squared + float(eps))


def _local_ncc_map(predicted, target, window=5, eps=1e-5):
    spatial_dims = predicted.dim() - 2
    padding = int(window) // 2
    if spatial_dims == 2:
        pool = lambda value: F.avg_pool2d(
            value, kernel_size=window, stride=1, padding=padding,
            count_include_pad=False,
        )
    elif spatial_dims == 3:
        pool = lambda value: F.avg_pool3d(
            value, kernel_size=window, stride=1, padding=padding,
            count_include_pad=False,
        )
    else:
        raise ValueError("Local NCC expects 2D or 3D tensors.")
    mean_predicted = pool(predicted)
    mean_target = pool(target)
    cross = pool(predicted * target) - mean_predicted * mean_target
    predicted_variance = pool(predicted.square()) - mean_predicted.square()
    target_variance = pool(target.square()) - mean_target.square()
    correlation = cross.square() / (
        torch.clamp(predicted_variance, min=0.0)
        * torch.clamp(target_variance, min=0.0)
        + float(eps)
    )
    return torch.clamp(correlation, 0.0, 1.0)


def multiscale_cardiac_edge_ncc_loss(
        predicted, target, roi, scales=(1, 2, 4), window=5, eps=1e-6):
    """ROI-weighted multi-scale NCC between in-plane cardiac edge maps."""
    if predicted.shape != target.shape:
        raise ValueError("Predicted and target tensors must have matching shapes.")
    if roi.shape[0] != predicted.shape[0] or roi.shape[2:] != predicted.shape[2:]:
        raise ValueError("ROI must have the same batch and spatial shape as the images.")
    predicted_edge = dense_inplane_gradient_magnitude(predicted)
    target_edge = dense_inplane_gradient_magnitude(target)
    spatial_dims = predicted.dim() - 2
    losses = []
    for scale in scales:
        scale = max(1, int(scale))
        current_predicted = predicted_edge
        current_target = target_edge
        current_roi = roi
        if scale > 1:
            if spatial_dims == 2:
                if min(predicted.shape[2:]) < scale:
                    continue
                current_predicted = F.avg_pool2d(predicted_edge, scale, scale)
                current_target = F.avg_pool2d(target_edge, scale, scale)
                current_roi = F.avg_pool2d(roi, scale, scale)
            else:
                if min(predicted.shape[2:4]) < scale:
                    continue
                kernel = (scale, scale, 1)
                current_predicted = F.avg_pool3d(predicted_edge, kernel, kernel)
                current_target = F.avg_pool3d(target_edge, kernel, kernel)
                current_roi = F.avg_pool3d(roi, kernel, kernel)
        local_window = min(int(window), *current_predicted.shape[2:])
        if local_window % 2 == 0:
            local_window -= 1
        if local_window < 3:
            continue
        correlation = _local_ncc_map(
            current_predicted, current_target, window=local_window
        )
        weight = torch.clamp(current_roi, 0.0, 1.0)
        if weight.size(1) == 1 and correlation.size(1) != 1:
            weight = weight.expand(-1, correlation.size(1), *weight.shape[2:])
        losses.append(1.0 - torch.sum(correlation * weight) / torch.clamp(
            torch.sum(weight), min=float(eps)
        ))
    if not losses:
        raise ValueError("No valid cardiac edge NCC scale.")
    return torch.stack(losses).mean()


def multiscale_dense_ncc_loss(predicted, target, scales=(1, 2, 4), window=5):
    """Local NCC over full dense frames at several in-plane resolutions."""
    if predicted.shape != target.shape:
        raise ValueError("predicted and target dense tensors must have matching shapes.")
    spatial_dims = predicted.dim() - 2
    if spatial_dims not in (2, 3):
        raise ValueError("Dense NCC expects 2D or 3D images.")
    losses = []
    for scale in scales:
        scale = max(1, int(scale))
        current_predicted = predicted
        current_target = target
        if scale > 1:
            if spatial_dims == 2:
                if min(predicted.shape[2:]) < scale:
                    continue
                current_predicted = F.avg_pool2d(predicted, kernel_size=scale, stride=scale)
                current_target = F.avg_pool2d(target, kernel_size=scale, stride=scale)
            else:
                if min(predicted.shape[2:4]) < scale:
                    continue
                kernel = (scale, scale, 1)
                current_predicted = F.avg_pool3d(predicted, kernel_size=kernel, stride=kernel)
                current_target = F.avg_pool3d(target, kernel_size=kernel, stride=kernel)
        local_window = min(int(window), *current_predicted.shape[2:])
        if local_window % 2 == 0:
            local_window -= 1
        if local_window < 3:
            continue
        losses.append(NCC(win=local_window)(current_predicted, current_target))
    if not losses:
        raise ValueError("No valid NCC scale for dense image shape %s." % (predicted.shape[2:],))
    return torch.stack(losses).mean()


def combine_similarity_losses(
        chamfer_terms, ncc_terms, lambda_dense_ncc=0.0, lambda_endpoint=0.0):
    """Combine sequential mean losses with an explicit final-frame objective."""
    if not chamfer_terms:
        raise ValueError("At least one Chamfer term is required.")
    chamfer = torch.stack(chamfer_terms).mean()
    zero = torch.zeros((), dtype=chamfer.dtype, device=chamfer.device)
    dense_ncc = torch.stack(ncc_terms).mean() if ncc_terms else zero
    endpoint_ncc = ncc_terms[-1] if ncc_terms else zero
    endpoint = chamfer_terms[-1] + endpoint_ncc
    combined = (
        chamfer
        + float(lambda_dense_ncc) * dense_ncc
        + float(lambda_endpoint) * endpoint
    )
    return combined, chamfer, dense_ncc, endpoint


def particle_cycle_closure_loss(states):
    """Mean squared ED material-point mismatch at the end of a cycle."""
    if states.size(0) < 2:
        return torch.zeros((), dtype=states.dtype, device=states.device)
    return torch.mean((states[-1] - states[0]) ** 2)


def build_learning_rate_scheduler(optimizer, config):
    """Build the optional registration learning-rate scheduler."""
    name = str(getattr(config, "lr_scheduler", "none")).lower()
    if name == "none":
        return None
    if name != "plateau":
        raise ValueError("lr_scheduler must be 'none' or 'plateau'.")
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(getattr(config, "lr_scheduler_factor", 0.5)),
        patience=int(getattr(config, "lr_scheduler_patience", 40)),
        threshold=float(getattr(config, "lr_scheduler_threshold", 1e-5)),
        threshold_mode="abs",
        min_lr=float(getattr(config, "min_learning_rate", 5e-5)),
    )


def sequence_pointcloud_registration(config, device, sequence, source_labels=None):
    clouds = frames_to_point_clouds(
        sequence,
        num_points=config.num_points,
        sampling=config.point_sampling,
        seed=config.seed,
        source_labels=source_labels,
        retain_source_label_points=config.retain_source_label_points,
        class_boundary_sampling=bool(
            getattr(config, "class_boundary_sampling", False)
        ),
        class_boundary_labels=getattr(
            config, "class_boundary_labels", (1, 2, 3)
        ),
        class_boundary_fraction=float(
            getattr(config, "class_boundary_fraction", 0.75)
        ),
        class_boundary_weights=getattr(
            config, "class_boundary_weights", (1.0, 1.0, 1.0)
        ),
    )
    source_points = torch.from_numpy(clouds[0]["points"]).to(device).unsqueeze(0)
    source_features = torch.from_numpy(clouds[0]["features"]).to(device).unsqueeze(0)
    target_points = [torch.from_numpy(cloud["points"]).to(device).unsqueeze(0) for cloud in clouds[1:]]
    target_features = [torch.from_numpy(cloud["features"]).to(device).unsqueeze(0) for cloud in clouds[1:]]
    lambda_dense_ncc = float(getattr(config, "lambda_dense_ncc", 0.0))
    lambda_endpoint = float(getattr(config, "lambda_endpoint", 0.0))
    lambda_cardiac_edge_ncc = float(getattr(config, "lambda_cardiac_edge_ncc", 0.0))
    lambda_cycle_closure = float(getattr(config, "lambda_cycle_closure", 0.0))
    use_cardiac_edge_ncc = lambda_cardiac_edge_ncc > 0.0 and source_labels is not None
    configured_edge_labels = getattr(config, "cardiac_edge_labels", None)
    class_balanced_edge_ncc = (
        use_cardiac_edge_ncc
        and configured_edge_labels is not None
        and len(configured_edge_labels) > 0
    )
    edge_class_labels = (
        tuple(int(value) for value in configured_edge_labels)
        if class_balanced_edge_ncc else ()
    )
    configured_edge_weights = getattr(config, "cardiac_edge_class_weights", None)
    edge_class_weights = None
    if class_balanced_edge_ncc:
        edge_class_weights = np.asarray(
            configured_edge_weights
            if configured_edge_weights is not None
            else np.ones(len(edge_class_labels), dtype=np.float32),
            dtype=np.float32,
        )
        edge_class_weights = edge_class_weights / edge_class_weights.sum()
    if lambda_cardiac_edge_ncc > 0.0 and source_labels is None:
        print("Cardiac edge NCC disabled: the selected source frame has no label.")
    use_dense_image_loss = (
        lambda_dense_ncc > 0.0 or lambda_endpoint > 0.0 or use_cardiac_edge_ncc
    )
    source_image = None
    source_dense_input = None
    source_roi = None
    target_images = None
    if use_dense_image_loss:
        source_image = torch.from_numpy(
            np.asarray(sequence[0], dtype=np.float32)
        ).to(device).unsqueeze(0).unsqueeze(0)
        source_dense_input = source_image
        if use_cardiac_edge_ncc:
            roi_arguments = {
                "dilation": int(getattr(config, "cardiac_roi_dilation", 8)),
                "soft_sigma": float(getattr(config, "cardiac_roi_soft_sigma", 1.5)),
            }
            if class_balanced_edge_ncc:
                source_roi_array = cardiac_class_rois_from_source_label(
                    source_labels,
                    class_labels=edge_class_labels,
                    **roi_arguments,
                )
                source_roi = torch.from_numpy(source_roi_array).to(device).unsqueeze(0)
            else:
                source_roi_array = cardiac_roi_from_source_label(
                    source_labels,
                    **roi_arguments,
                )
                source_roi = (
                    torch.from_numpy(source_roi_array).to(device).unsqueeze(0).unsqueeze(0)
                )
            source_dense_input = torch.cat([source_image, source_roi], dim=1)
        target_images = [
            torch.from_numpy(np.asarray(frame, dtype=np.float32)).to(device).unsqueeze(0).unsqueeze(0)
            for frame in sequence[1:]
        ]

    frame_times = config.frame_times.to(device=device, dtype=source_points.dtype)
    time_span = max(float(torch.abs(frame_times[-1] - frame_times[0]).item()), 1.0)
    model = PointODEVelocityField(
        source_points=source_points[0],
        source_features=source_features[0],
        hidden_channels=config.point_hidden_channels,
        coarse_channels=config.point_coarse_channels,
        coarse_points=config.point_coarse_points,
        neighbors=config.point_neighbors,
        ode_iterations=config.point_ode_iterations,
        bottleneck_ratio=config.point_bottleneck_ratio,
        time_scale=time_span,
        velocity_scale=config.velocity_scale,
        smoothing_passes=config.point_smoothing_passes,
    ).to(device)
    ode = SequentialNeuralODE(
        model,
        steps_per_interval=config.steps_per_interval,
        step_size=config.STEP_SIZE,
        ode_solve=config.ode_solver,
        use_adjoint=not config.no_adjoint,
    ).to(device)
    optimizer = torch.optim.Adam(ode.parameters(), lr=config.lr, amsgrad=True)
    scheduler = build_learning_rate_scheduler(optimizer, config)
    if class_balanced_edge_ncc:
        print(
            "Class-balanced cardiac edge NCC: labels=%s normalized_weights=%s"
            % (list(edge_class_labels), edge_class_weights.tolist())
        )
    if bool(getattr(config, "class_boundary_sampling", False)):
        boundary_labels = list(getattr(config, "class_boundary_labels", (1, 2, 3)))
        print(
            "Class-balanced source boundary sampling: labels=%s fraction=%.3f weights=%s"
            % (
                boundary_labels,
                float(getattr(config, "class_boundary_fraction", 0.75)),
                list(getattr(config, "class_boundary_weights", (1.0, 1.0, 1.0))),
            )
        )
        sampled_source_labels = clouds[0].get("labels")
        if sampled_source_labels is not None:
            print(
                "Sampled source points by label: background=%d %s"
                % (
                    int(np.sum(sampled_source_labels == 0)),
                    " ".join(
                        "label_%d=%d"
                        % (int(label), int(np.sum(sampled_source_labels == int(label))))
                        for label in boundary_labels
                    ),
                )
            )
    if scheduler is not None:
        print(
            "LR scheduler: ReduceLROnPlateau factor=%.3f patience=%d "
            "threshold=%.3e min_lr=%.3e"
            % (
                float(getattr(config, "lr_scheduler_factor", 0.5)),
                int(getattr(config, "lr_scheduler_patience", 40)),
                float(getattr(config, "lr_scheduler_threshold", 1e-5)),
                float(getattr(config, "min_learning_rate", 5e-5)),
            )
        )

    best = None
    best_loss = None
    stale_epochs = 0
    for epoch in range(config.epoches):
        states, velocities = ode(source_points, frame_times)
        chamfer_terms = []
        ncc_terms = []
        cardiac_edge_terms = []
        cardiac_edge_class_terms = [list() for _ in edge_class_labels]
        for frame_index in range(1, states.size(0)):
            chamfer_terms.append(feature_aware_chamfer(
                states[frame_index],
                source_features,
                target_points[frame_index - 1],
                target_features[frame_index - 1],
                feature_weight=config.lambda_feature,
                chunk_size=config.chamfer_chunk_size,
            ))
            if use_dense_image_loss:
                warped_dense = warp_source_from_point_state(
                    source_dense_input,
                    source_points,
                    states[frame_index],
                    sigma=float(getattr(config, "dense_splat_sigma", 1.5)),
                )
                predicted_image = warped_dense[:, :1]
                if lambda_dense_ncc > 0.0 or lambda_endpoint > 0.0:
                    ncc_terms.append(multiscale_dense_ncc_loss(
                        predicted_image,
                        target_images[frame_index - 1],
                        scales=getattr(config, "ncc_scales", (1, 2, 4)),
                        window=int(getattr(config, "ncc_window", 5)),
                    ))
                if use_cardiac_edge_ncc:
                    warped_roi = warped_dense[:, 1:]
                    cardiac_roi = torch.maximum(source_roi, warped_roi)
                    if class_balanced_edge_ncc:
                        frame_class_losses = []
                        for class_index in range(len(edge_class_labels)):
                            class_loss = multiscale_cardiac_edge_ncc_loss(
                                predicted_image,
                                target_images[frame_index - 1],
                                cardiac_roi[:, class_index:class_index + 1],
                                scales=getattr(config, "ncc_scales", (1, 2, 4)),
                                window=int(getattr(config, "ncc_window", 5)),
                            )
                            cardiac_edge_class_terms[class_index].append(class_loss)
                            frame_class_losses.append(class_loss)
                        weight_tensor = torch.as_tensor(
                            edge_class_weights,
                            dtype=predicted_image.dtype,
                            device=predicted_image.device,
                        )
                        cardiac_edge_terms.append(
                            torch.sum(torch.stack(frame_class_losses) * weight_tensor)
                        )
                    else:
                        cardiac_edge_terms.append(multiscale_cardiac_edge_ncc_loss(
                            predicted_image,
                            target_images[frame_index - 1],
                            cardiac_roi,
                            scales=getattr(config, "ncc_scales", (1, 2, 4)),
                            window=int(getattr(config, "ncc_window", 5)),
                        ))
        similarity, chamfer, dense_ncc, endpoint = combine_similarity_losses(
            chamfer_terms,
            ncc_terms,
            lambda_dense_ncc=lambda_dense_ncc,
            lambda_endpoint=lambda_endpoint,
        )
        zero = torch.zeros((), dtype=chamfer.dtype, device=chamfer.device)
        cardiac_edge_ncc = (
            torch.stack(cardiac_edge_terms).mean() if cardiac_edge_terms else zero
        )
        cardiac_edge_endpoint = cardiac_edge_terms[-1] if cardiac_edge_terms else zero
        cardiac_edge_class_losses = [
            torch.stack(terms).mean() if terms else zero
            for terms in cardiac_edge_class_terms
        ]
        similarity = similarity + lambda_cardiac_edge_ncc * (
            cardiac_edge_ncc + lambda_endpoint * cardiac_edge_endpoint
        )
        endpoint = endpoint + lambda_cardiac_edge_ncc * cardiac_edge_endpoint
        smooth = config.lambda_smooth * graph_smoothness(states, model.full_knn)
        rigidity = config.lambda_rigid * graph_rigidity(states, source_points, model.full_knn)
        acceleration = config.lambda_acceleration * temporal_acceleration(states, frame_times)
        velocity_magnitude = config.lambda_v * torch.mean(velocities ** 2)
        cycle_closure_raw = particle_cycle_closure_loss(states)
        cycle_closure = lambda_cycle_closure * cycle_closure_raw
        loss = (
            similarity + smooth + rigidity + acceleration + velocity_magnitude
            + cycle_closure
        )

        if not torch.isfinite(loss):
            if best is not None:
                print("Non-finite point-cloud loss; returning best finite checkpoint.")
                break
            raise RuntimeError("Point-cloud registration produced a non-finite loss.")

        optimizer.zero_grad()
        loss.backward()
        if config.grad_clip is not None and config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(ode.parameters(), config.grad_clip)
        optimizer.step()

        current = float(loss.item())
        previous_lr = float(optimizer.param_groups[0]["lr"])
        if scheduler is not None:
            scheduler.step(current)
        learning_rate = float(optimizer.param_groups[0]["lr"])
        if learning_rate < previous_lr:
            print(
                "---LR scheduler reduced learning rate: %.6g -> %.6g at iteration %d---"
                % (previous_lr, learning_rate, epoch + 1)
            )
        if (epoch + 1) % config.print_every == 0:
            displacement = torch.linalg.vector_norm(states[-1] - states[0], dim=-1)
            print(
                "Iteration: %d loss: %.5e chamfer: %.5e dense_ncc: %.5e "
                "cardiac_edge_ncc: %.5e endpoint: %.5e "
                "cycle: %.5e smooth: %.5e rigid: %.5e accel: %.5e "
                "disp_mean: %.5e lr: %.3e"
                % (
                    epoch + 1,
                    current,
                    float(chamfer.item()),
                    float(dense_ncc.item()),
                    float(cardiac_edge_ncc.item()),
                    float(endpoint.item()),
                    float(cycle_closure_raw.item()),
                    float(smooth.item()),
                    float(rigidity.item()),
                    float(acceleration.item()),
                    float(displacement.mean().item()),
                    learning_rate,
                )
            )
            if cardiac_edge_class_losses:
                print(
                    "  cardiac_edge_ncc_by_class: %s"
                    % " ".join(
                        "label_%d=%.5e" % (label, float(class_loss.item()))
                        for label, class_loss in zip(
                            edge_class_labels, cardiac_edge_class_losses
                        )
                    )
                )

        if best_loss is None or current < best_loss - config.early_stopping_delta:
            best_loss = current
            stale_epochs = 0
            best = {
                "states": states.detach().cpu().clone(),
                "source_points": source_points.detach().cpu().clone(),
                "source_features": source_features.detach().cpu().clone(),
                "target_points": [value.detach().cpu().clone() for value in target_points],
                "target_features": [value.detach().cpu().clone() for value in target_features],
                "loss": best_loss,
                "chamfer_loss": float(chamfer.item()),
                "dense_ncc_loss": float(dense_ncc.item()),
                "cardiac_edge_ncc_loss": float(cardiac_edge_ncc.item()),
                "cardiac_edge_class_labels": np.asarray(edge_class_labels, dtype=np.int16),
                "cardiac_edge_class_weights": (
                    np.asarray(edge_class_weights, dtype=np.float32)
                    if edge_class_weights is not None
                    else np.empty(0, dtype=np.float32)
                ),
                "cardiac_edge_class_losses": np.asarray(
                    [float(value.item()) for value in cardiac_edge_class_losses],
                    dtype=np.float32,
                ),
                "endpoint_loss": float(endpoint.item()),
                "cycle_closure_loss": float(cycle_closure_raw.item()),
                "learning_rate": learning_rate,
                "source_sample_labels": (
                    np.asarray(clouds[0]["labels"], dtype=np.int16)
                    if clouds[0].get("labels") is not None
                    else np.empty(0, dtype=np.int16)
                ),
                "class_boundary_sampling": bool(
                    getattr(config, "class_boundary_sampling", False)
                ),
                "class_boundary_labels": np.asarray(
                    getattr(config, "class_boundary_labels", (1, 2, 3)),
                    dtype=np.int16,
                ),
                "class_boundary_fraction": float(
                    getattr(config, "class_boundary_fraction", 0.75)
                ),
                "class_boundary_weights": np.asarray(
                    getattr(config, "class_boundary_weights", (1.0, 1.0, 1.0)),
                    dtype=np.float32,
                ),
                "clouds": clouds,
            }
        else:
            stale_epochs += 1
        if config.early_stopping_patience > 0 and stale_epochs >= config.early_stopping_patience:
            print("Early stopping after %d stale iterations." % stale_epochs)
            break
    return best


def point_trajectory_to_dense_backward_field(source_points, deformed_points, shape, neighbors=3):
    """Interpolate forward particles into a dense backward sampling field."""
    source_voxel = normalized_to_voxel(source_points, shape)
    deformed_voxel = normalized_to_voxel(deformed_points, shape)
    grid = voxel_grid(shape)
    k = max(1, min(int(neighbors), deformed_voxel.shape[0]))
    distance, indices = cKDTree(deformed_voxel).query(grid, k=k)
    if k == 1:
        source_coordinates = source_voxel[indices]
    else:
        weights = 1.0 / np.maximum(distance, 1e-6)
        weights /= weights.sum(axis=1, keepdims=True)
        source_coordinates = np.sum(source_voxel[indices] * weights[..., None], axis=1)
    field = source_coordinates - grid
    return field.reshape(tuple(shape) + (len(shape),)).astype(np.float32)


def warp_with_backward_field(source, field, order):
    grid = np.stack(np.meshgrid(
        *[np.arange(size, dtype=np.float32) for size in source.shape], indexing="ij"
    ), axis=0)
    coordinates = grid + np.moveaxis(field, -1, 0)
    return ndimage.map_coordinates(
        np.asarray(source), coordinates, order=order, mode="nearest", prefilter=order > 1
    )
