"""PointODE-style velocity field for sequence-specific point-cloud registration.

The original PointODE is a classification backbone.  This module keeps its
point-wise normalization, local KNN grouping, time concatenation, shared ODE
feature blocks, and hierarchical aggregation, but replaces the classifier with
a full-resolution decoder and a per-point velocity head.
"""

import math

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from NeuralODE import ODEF


def _knn_indices(reference_points, query_points, k):
    reference = np.asarray(reference_points, dtype=np.float32)
    query = np.asarray(query_points, dtype=np.float32)
    if reference.shape[0] == 0:
        raise ValueError("Cannot build a KNN graph from an empty point cloud.")
    k = max(1, min(int(k), reference.shape[0]))
    _, indices = cKDTree(reference).query(query, k=k)
    if k == 1:
        indices = indices[:, None]
    return np.asarray(indices, dtype=np.int64)


def _farthest_point_indices(points, count):
    """Deterministic CPU FPS used once when a sequence-specific model is built."""
    points = np.asarray(points, dtype=np.float32)
    count = max(1, min(int(count), points.shape[0]))
    selected = np.empty(count, dtype=np.int64)
    centroid = points.mean(axis=0, keepdims=True)
    selected[0] = int(np.argmax(np.sum((points - centroid) ** 2, axis=1)))
    min_distance = np.sum((points - points[selected[0]]) ** 2, axis=1)
    for i in range(1, count):
        selected[i] = int(np.argmax(min_distance))
        distance = np.sum((points - points[selected[i]]) ** 2, axis=1)
        min_distance = np.minimum(min_distance, distance)
    return selected


def _time_column(t, batch, points, dtype, device, scale=1.0):
    value = torch.as_tensor(0.0 if t is None else t, dtype=dtype, device=device).reshape(())
    value = value / max(float(scale), 1e-8)
    return torch.ones(batch, points, 1, dtype=dtype, device=device) * value


class PointWiseLocalAggregation(nn.Module):
    """PointODE point-wise normalization followed by shared local MLP pooling."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(in_channels * 2, out_channels),
            nn.LayerNorm(out_channels),
            nn.SiLU(),
        )

    def forward(self, features, neighbor_indices, center_indices):
        # features: [B, N, C], neighbor_indices: [M, K], center_indices: [M]
        neighbors = features[:, neighbor_indices, :]
        centers = features[:, center_indices, :].unsqueeze(2)
        residual = neighbors - centers
        mean = residual.mean(dim=-1, keepdim=True)
        variance = torch.mean((residual - mean) ** 2, dim=-1, keepdim=True)
        normalized = residual / torch.sqrt(variance + 1e-5)
        centers = centers.expand(-1, -1, neighbors.size(2), -1)
        local = self.projection(torch.cat([normalized, centers], dim=-1))
        return local.max(dim=2).values


class ODEPBlock(nn.Module):
    """Reusable residual MLP integrated for a small continuous-depth interval."""

    def __init__(self, channels, iterations=4, bottleneck_ratio=4, time_scale=1.0):
        super().__init__()
        hidden = max(8, int(math.ceil(channels / float(bottleneck_ratio))))
        self.iterations = max(1, int(iterations))
        self.time_scale = time_scale
        self.func = nn.Sequential(
            nn.Linear(channels + 2, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden + 2, channels),
            nn.LayerNorm(channels),
        )

    def forward(self, features, physical_time=None):
        batch, points, _ = features.shape
        physical = _time_column(
            physical_time, batch, points, features.dtype, features.device, self.time_scale
        )
        step = 1.0 / self.iterations
        state = features
        for i in range(self.iterations):
            depth = torch.full_like(physical, i * step)
            first = self.func[:3](torch.cat([state, physical, depth], dim=-1))
            derivative = self.func[3:](torch.cat([first, physical, depth], dim=-1))
            state = state + step * derivative
        return state


class PointODEVelocityField(ODEF):
    """Hierarchical PointODE encoder-decoder producing velocity for every particle."""

    def __init__(
            self,
            source_points,
            source_features,
            hidden_channels=64,
            coarse_channels=96,
            coarse_points=256,
            neighbors=12,
            ode_iterations=4,
            bottleneck_ratio=4,
            time_scale=1.0,
            velocity_scale=0.25,
            smoothing_passes=1):
        super().__init__()
        source_points = torch.as_tensor(source_points, dtype=torch.float32)
        source_features = torch.as_tensor(source_features, dtype=torch.float32)
        if source_points.dim() != 2:
            raise ValueError("source_points must have shape [N, D].")
        if source_features.dim() != 2 or source_features.size(0) != source_points.size(0):
            raise ValueError("source_features must have shape [N, F] with the same N as source_points.")

        points_np = source_points.detach().cpu().numpy()
        num_points = source_points.size(0)
        coarse_points = max(1, min(int(coarse_points), num_points))
        full_indices = np.arange(num_points, dtype=np.int64)
        coarse_indices = _farthest_point_indices(points_np, coarse_points)
        full_knn = _knn_indices(points_np, points_np, neighbors)
        coarse_knn = _knn_indices(points_np, points_np[coarse_indices], neighbors)
        interpolation_knn = _knn_indices(points_np[coarse_indices], points_np, min(3, coarse_points))
        coarse_xyz = points_np[coarse_indices]
        interp_distance = np.linalg.norm(
            points_np[:, None, :] - coarse_xyz[interpolation_knn], axis=-1
        )
        interp_weight = 1.0 / np.maximum(interp_distance, 1e-6)
        interp_weight /= interp_weight.sum(axis=1, keepdims=True)

        graph_xyz = points_np[full_knn]
        graph_distance = np.linalg.norm(points_np[:, None, :] - graph_xyz, axis=-1)
        positive = graph_distance[graph_distance > 0]
        sigma = float(np.median(positive)) if positive.size else 1.0
        graph_weight = np.exp(-(graph_distance ** 2) / max(2.0 * sigma * sigma, 1e-8))
        graph_weight /= np.maximum(graph_weight.sum(axis=1, keepdims=True), 1e-8)

        self.register_buffer("source_features", source_features)
        self.register_buffer("full_indices", torch.from_numpy(full_indices))
        self.register_buffer("coarse_indices", torch.from_numpy(coarse_indices))
        self.register_buffer("full_knn", torch.from_numpy(full_knn))
        self.register_buffer("coarse_knn", torch.from_numpy(coarse_knn))
        self.register_buffer("interpolation_knn", torch.from_numpy(interpolation_knn))
        self.register_buffer("interpolation_weight", torch.from_numpy(interp_weight.astype(np.float32)))
        self.register_buffer("graph_weight", torch.from_numpy(graph_weight.astype(np.float32)))

        spatial_dims = source_points.size(1)
        feature_dims = source_features.size(1)
        self.time_scale = time_scale
        self.velocity_scale = float(velocity_scale)
        self.smoothing_passes = max(0, int(smoothing_passes))

        self.embedding = nn.Sequential(
            nn.Linear(spatial_dims + feature_dims, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.SiLU(),
        )
        self.local_full = PointWiseLocalAggregation(hidden_channels, hidden_channels)
        self.ode_full = ODEPBlock(
            hidden_channels, ode_iterations, bottleneck_ratio, time_scale=time_scale
        )
        self.local_coarse = PointWiseLocalAggregation(hidden_channels, coarse_channels)
        self.ode_coarse = ODEPBlock(
            coarse_channels, ode_iterations, bottleneck_ratio, time_scale=time_scale
        )
        self.velocity_head = nn.Sequential(
            nn.Linear(hidden_channels + coarse_channels + spatial_dims + 1, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, spatial_dims),
            nn.Tanh(),
        )

    def smooth_velocity(self, velocity):
        weights = self.graph_weight.unsqueeze(0).unsqueeze(-1)
        for _ in range(self.smoothing_passes):
            velocity = torch.sum(velocity[:, self.full_knn, :] * weights, dim=2)
        return velocity

    def forward(self, points, t=None):
        if points.dim() != 3:
            raise ValueError("PointODEVelocityField expects points with shape [B, N, D].")
        features = self.source_features.unsqueeze(0).expand(points.size(0), -1, -1)
        embedded = self.embedding(torch.cat([points, features], dim=-1))
        full = self.local_full(embedded, self.full_knn, self.full_indices)
        full = self.ode_full(full, physical_time=t)

        coarse = self.local_coarse(full, self.coarse_knn, self.coarse_indices)
        coarse = self.ode_coarse(coarse, physical_time=t)
        interpolated = torch.sum(
            coarse[:, self.interpolation_knn, :]
            * self.interpolation_weight.unsqueeze(0).unsqueeze(-1),
            dim=2,
        )
        time = _time_column(t, points.size(0), points.size(1), points.dtype, points.device, self.time_scale)
        velocity = self.velocity_head(torch.cat([full, interpolated, points, time], dim=-1))
        return self.smooth_velocity(velocity * self.velocity_scale)

