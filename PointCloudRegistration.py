"""Utilities and optimizer for sequential point-cloud NODEO registration."""

import numpy as np
import torch
from scipy import ndimage
from scipy.spatial import cKDTree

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


def _sample_indices(frame, num_points, sampling, seed, required_mask=None):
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
    remaining = num_points - required.size
    if remaining <= 0:
        return required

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
    return np.sort(np.concatenate([required, sampled]).astype(np.int64))


def frame_to_point_cloud(
        frame,
        num_points=1024,
        sampling="gradient",
        seed=0,
        labels=None,
        retain_label_points=False):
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
    indices = _sample_indices(frame, num_points, sampling, seed, required_mask=required_mask)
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
        retain_source_label_points=False):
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


def sequence_pointcloud_registration(config, device, sequence, source_labels=None):
    clouds = frames_to_point_clouds(
        sequence,
        num_points=config.num_points,
        sampling=config.point_sampling,
        seed=config.seed,
        source_labels=source_labels,
        retain_source_label_points=config.retain_source_label_points,
    )
    source_points = torch.from_numpy(clouds[0]["points"]).to(device).unsqueeze(0)
    source_features = torch.from_numpy(clouds[0]["features"]).to(device).unsqueeze(0)
    target_points = [torch.from_numpy(cloud["points"]).to(device).unsqueeze(0) for cloud in clouds[1:]]
    target_features = [torch.from_numpy(cloud["features"]).to(device).unsqueeze(0) for cloud in clouds[1:]]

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

    best = None
    best_loss = None
    stale_epochs = 0
    for epoch in range(config.epoches):
        states, velocities = ode(source_points, frame_times)
        similarity = torch.zeros((), dtype=source_points.dtype, device=device)
        for frame_index in range(1, states.size(0)):
            similarity = similarity + feature_aware_chamfer(
                states[frame_index],
                source_features,
                target_points[frame_index - 1],
                target_features[frame_index - 1],
                feature_weight=config.lambda_feature,
                chunk_size=config.chamfer_chunk_size,
            )
        similarity = similarity / max(states.size(0) - 1, 1)
        smooth = config.lambda_smooth * graph_smoothness(states, model.full_knn)
        rigidity = config.lambda_rigid * graph_rigidity(states, source_points, model.full_knn)
        acceleration = config.lambda_acceleration * temporal_acceleration(states, frame_times)
        velocity_magnitude = config.lambda_v * torch.mean(velocities ** 2)
        loss = similarity + smooth + rigidity + acceleration + velocity_magnitude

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
        if (epoch + 1) % config.print_every == 0:
            displacement = torch.linalg.vector_norm(states[-1] - states[0], dim=-1)
            print(
                "Iteration: %d loss: %.5e chamfer: %.5e smooth: %.5e rigid: %.5e accel: %.5e disp_mean: %.5e"
                % (
                    epoch + 1,
                    current,
                    float(similarity.item()),
                    float(smooth.item()),
                    float(rigidity.item()),
                    float(acceleration.item()),
                    float(displacement.mean().item()),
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
