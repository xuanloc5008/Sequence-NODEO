"""Uncertainty-guided Gaussian splatting for PointODE registration outputs.

This module intentionally implements image/voxel-domain Gaussian splatting,
not a calibrated multi-view 3DGS camera renderer.  It therefore works for the
2D ACDC slices and for cropped 3D medical volumes used by this repository.
"""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from SectorCorrectNODEOLabels import (
    LV_LABEL,
    MYO_LABEL,
    RV_LABEL,
    rv_topology_ok,
    topology_metrics,
    topology_ok,
)


def estimate_gaussian_scales(points, neighbors=4, scale_multiplier=1.25):
    """Estimate an isotropic Gaussian sigma from canonical point spacing."""
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] == 0:
        raise ValueError("points must have shape [N, D] with N > 0.")
    if points.shape[0] == 1:
        return np.ones(1, dtype=np.float32) * max(float(scale_multiplier), 0.35)
    k = max(2, min(int(neighbors) + 1, points.shape[0]))
    distance, _ = cKDTree(points).query(points, k=k)
    if k == 2:
        local = distance[:, 1]
    else:
        local = np.median(distance[:, 1:], axis=1)
    positive = local[local > 1e-6]
    fallback = float(np.median(positive)) if positive.size else 1.0
    local = np.where(local > 1e-6, local, fallback)
    return np.maximum(local * float(scale_multiplier), 0.35).astype(np.float32)


def gaussian_splat_to_grid(
        centers,
        values,
        shape,
        scales=None,
        opacity=None,
        neighbors=12):
    """Render point values to a 2D/3D grid using normalized Gaussian weights."""
    centers = np.asarray(centers, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    if centers.ndim != 2 or centers.shape[1] != len(shape):
        raise ValueError("centers must have shape [N, len(shape)].")
    if values.shape[0] != centers.shape[0]:
        raise ValueError("values and centers must have the same number of points.")
    scalar_values = values.ndim == 1
    if scalar_values:
        values = values[:, None]
    if scales is None:
        scales = estimate_gaussian_scales(centers)
    scales = np.broadcast_to(np.asarray(scales, dtype=np.float32).reshape(-1), (centers.shape[0],))
    if opacity is None:
        opacity = np.ones(centers.shape[0], dtype=np.float32)
    opacity = np.broadcast_to(np.asarray(opacity, dtype=np.float32).reshape(-1), (centers.shape[0],))

    axes = [np.arange(int(size), dtype=np.float32) for size in shape]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(shape))
    k = max(1, min(int(neighbors), centers.shape[0]))
    distance, indices = cKDTree(centers).query(grid, k=k)
    if k == 1:
        distance = distance[:, None]
        indices = indices[:, None]
    sigma = np.maximum(scales[indices], 1e-4)
    weights = opacity[indices] * np.exp(-0.5 * (distance / sigma) ** 2)
    weight_sum = weights.sum(axis=1)
    normalized = weights / np.maximum(weight_sum[:, None], 1e-8)
    rendered = np.sum(values[indices] * normalized[..., None], axis=1)
    density = 1.0 - np.exp(-weight_sum)
    rendered = rendered.reshape(tuple(shape) + (values.shape[1],)).astype(np.float32)
    density = density.reshape(shape).astype(np.float32)
    if scalar_values:
        rendered = rendered[..., 0]
    return rendered, density


def label_probability_splat(
        centers,
        point_labels,
        shape,
        labels=(0, 1, 2, 3),
        scales=None,
        opacity=None,
        neighbors=12):
    point_labels = np.asarray(point_labels).reshape(-1)
    labels = np.asarray(labels, dtype=np.int16)
    one_hot = (point_labels[:, None] == labels[None, :]).astype(np.float32)
    probabilities, density = gaussian_splat_to_grid(
        centers,
        one_hot,
        shape,
        scales=scales,
        opacity=opacity,
        neighbors=neighbors,
    )
    probabilities /= np.maximum(probabilities.sum(axis=-1, keepdims=True), 1e-8)
    return probabilities, density, labels


def _binary_disk(radius):
    radius = max(0, int(radius))
    if radius == 0:
        return np.ones((1, 1), dtype=bool)
    yy, xx = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return yy * yy + xx * xx <= radius * radius


def _complete_topology_ok(metrics):
    lv_ok = (metrics["lv_betti0"], metrics["lv_betti1"]) in ((0, 0), (1, 0))
    epi_ok = (metrics["epi_betti0"], metrics["epi_betti1"]) in ((0, 0), (1, 0))
    return topology_ok(metrics) and rv_topology_ok(metrics) and lv_ok and epi_ok


def topology_error_score(metrics):
    return int(not topology_ok(metrics)) + int(not rv_topology_ok(metrics)) + int(
        (metrics["lv_betti0"], metrics["lv_betti1"]) not in ((0, 0), (1, 0))
    ) + int((metrics["epi_betti0"], metrics["epi_betti1"]) not in ((0, 0), (1, 0)))


def _slice_uncertainty(label_slice, dilation_radius=2, boundary_radius=2):
    metrics = topology_metrics(label_slice)
    if _complete_topology_ok(metrics):
        return np.zeros(label_slice.shape, dtype=np.float32), metrics

    structure = _binary_disk(dilation_radius)
    uncertainty = np.zeros(label_slice.shape, dtype=bool)
    if not rv_topology_ok(metrics):
        rv = label_slice == RV_LABEL
        uncertainty |= ndimage.binary_dilation(
            np.logical_or(rv, ndimage.binary_fill_holes(rv)), structure=structure
        )
    if not topology_ok(metrics) or (
            metrics["epi_betti0"], metrics["epi_betti1"]
    ) not in ((0, 0), (1, 0)):
        epi = np.logical_or(label_slice == MYO_LABEL, label_slice == LV_LABEL)
        uncertainty |= ndimage.binary_dilation(
            np.logical_or(epi, ndimage.binary_fill_holes(epi)), structure=structure
        )
    if (metrics["lv_betti0"], metrics["lv_betti1"]) not in ((0, 0), (1, 0)):
        lv = label_slice == LV_LABEL
        uncertainty |= ndimage.binary_dilation(
            np.logical_or(lv, ndimage.binary_fill_holes(lv)), structure=structure
        )

    foreground = label_slice > 0
    if np.any(foreground):
        boundary_structure = _binary_disk(boundary_radius)
        outer = ndimage.binary_dilation(foreground, structure=boundary_structure)
        inner = ndimage.binary_erosion(foreground, structure=boundary_structure)
        uncertainty |= np.logical_xor(outer, inner)
    return uncertainty.astype(np.float32), metrics


def derive_topology_uncertainty(labels, dilation_radius=2, boundary_radius=2):
    """Return a local uncertainty mask and per-slice topology diagnostics."""
    labels = np.asarray(labels)
    if labels.ndim == 2:
        uncertainty, metrics = _slice_uncertainty(
            labels, dilation_radius=dilation_radius, boundary_radius=boundary_radius
        )
        row = dict(metrics)
        row.update({"slice": 0, "topology_ok": int(_complete_topology_ok(metrics))})
        return uncertainty, [row]
    if labels.ndim != 3:
        raise ValueError("Topology uncertainty expects a 2D label or a 3D stack of 2D slices.")
    uncertainty = np.zeros(labels.shape, dtype=np.float32)
    rows = []
    for slice_index in range(labels.shape[2]):
        current, metrics = _slice_uncertainty(
            labels[:, :, slice_index],
            dilation_radius=dilation_radius,
            boundary_radius=boundary_radius,
        )
        uncertainty[:, :, slice_index] = current
        row = dict(metrics)
        row.update({"slice": slice_index, "topology_ok": int(_complete_topology_ok(metrics))})
        rows.append(row)
    return uncertainty, rows


def combine_pointcloud_topology_uncertainty(
        label_uncertainty,
        labels,
        pointcloud_uncertainty_score,
        boundary_radius=3):
    """Project a global persistence-diagram drift score onto label boundaries."""
    score = float(np.clip(pointcloud_uncertainty_score, 0.0, 1.0))
    if score <= 0:
        return np.asarray(label_uncertainty, dtype=np.float32)
    labels = np.asarray(labels)

    def boundary_band(label_slice):
        foreground = label_slice > 0
        if not np.any(foreground):
            return np.zeros(label_slice.shape, dtype=np.float32)
        structure = _binary_disk(boundary_radius)
        outer = ndimage.binary_dilation(foreground, structure=structure)
        inner = ndimage.binary_erosion(foreground, structure=structure)
        return np.logical_xor(outer, inner).astype(np.float32)

    if labels.ndim == 2:
        persistence_uncertainty = score * boundary_band(labels)
    elif labels.ndim == 3:
        persistence_uncertainty = np.zeros(labels.shape, dtype=np.float32)
        for slice_index in range(labels.shape[2]):
            persistence_uncertainty[:, :, slice_index] = score * boundary_band(
                labels[:, :, slice_index]
            )
    else:
        raise ValueError("Point-cloud topology uncertainty expects 2D or 3D labels.")
    base = np.clip(np.asarray(label_uncertainty, dtype=np.float32), 0.0, 1.0)
    return (1.0 - (1.0 - base) * (1.0 - persistence_uncertainty)).astype(np.float32)


def fuse_uncertain_render(
        provisional_image,
        rendered_image,
        provisional_labels,
        rendered_probabilities,
        rendered_label_values,
        topology_uncertainty,
        density,
        topology_guard=True):
    """Fuse Gaussian outputs only where propagated topology is uncertain."""
    confidence = np.clip(np.asarray(density, dtype=np.float32), 0.0, 1.0)
    blend = np.clip(np.asarray(topology_uncertainty, dtype=np.float32), 0.0, 1.0) * confidence
    corrected_image = (
        (1.0 - blend) * np.asarray(provisional_image, dtype=np.float32)
        + blend * np.asarray(rendered_image, dtype=np.float32)
    )

    label_values = np.asarray(rendered_label_values, dtype=np.int16)
    provisional_one_hot = (
        np.asarray(provisional_labels)[..., None] == label_values.reshape((1,) * provisional_labels.ndim + (-1,))
    ).astype(np.float32)
    probabilities = (
        (1.0 - blend[..., None]) * provisional_one_hot
        + blend[..., None] * np.asarray(rendered_probabilities, dtype=np.float32)
    )
    probabilities /= np.maximum(probabilities.sum(axis=-1, keepdims=True), 1e-8)
    fused_labels = label_values[np.argmax(probabilities, axis=-1)]

    if topology_guard:
        if fused_labels.ndim == 2:
            before = topology_error_score(topology_metrics(provisional_labels))
            after = topology_error_score(topology_metrics(fused_labels))
            if after > before:
                fused_labels = np.asarray(provisional_labels).copy()
                probabilities = provisional_one_hot
        else:
            for slice_index in range(fused_labels.shape[2]):
                provisional_slice = provisional_labels[:, :, slice_index]
                fused_slice = fused_labels[:, :, slice_index]
                if topology_error_score(topology_metrics(fused_slice)) > topology_error_score(
                        topology_metrics(provisional_slice)):
                    fused_labels[:, :, slice_index] = provisional_slice
                    probabilities[:, :, slice_index] = provisional_one_hot[:, :, slice_index]
    return corrected_image.astype(np.float32), probabilities.astype(np.float32), fused_labels.astype(np.int16)
