"""Derive full-cycle RV mechanics and myocardial strain from PointODE.

The PointODE particle trajectory provides material correspondence. Propagated
labels are used as an anatomical confidence/QC signal; they never reassign a
particle's ED anatomical label or region.
"""

import argparse
import csv
import json
import os

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree


def normalized_to_physical(points, shape, spacing):
    points = np.asarray(points, dtype=np.float64)
    scale = np.maximum(np.asarray(shape, dtype=np.float64) - 1.0, 1.0)
    return (points + 1.0) * 0.5 * scale * np.asarray(spacing, dtype=np.float64)


def normalized_to_voxel(points, shape):
    points = np.asarray(points, dtype=np.float64)
    scale = np.maximum(np.asarray(shape, dtype=np.float64) - 1.0, 1.0)
    return (points + 1.0) * 0.5 * scale


def interpolate_material_trajectory(
        particle_reference, particle_states, material_reference, neighbors=8):
    """Interpolate a forward material trajectory from PointODE particles."""
    k = min(max(1, int(neighbors)), particle_reference.shape[0])
    distances, indices = cKDTree(particle_reference).query(material_reference, k=k)
    if k == 1:
        distances = distances[:, None]
        indices = indices[:, None]
    bandwidth = np.maximum(np.median(distances, axis=1), 1e-3)
    weights = np.exp(-0.5 * (distances / bandwidth[:, None]) ** 2)
    exact = distances[:, 0] < 1e-8
    if np.any(exact):
        weights[exact] = 0.0
        weights[exact, 0] = 1.0
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    particle_displacement = particle_states - particle_reference[None]
    material_displacement = np.einsum(
        "mk,tmki->tmi", weights, particle_displacement[:, indices, :]
    )
    return material_reference[None] + material_displacement, distances[:, 0]


def deterministic_subsample(points, maximum, seed):
    if maximum is None or int(maximum) <= 0 or points.shape[0] <= int(maximum):
        return points
    rng = np.random.default_rng(int(seed))
    selected = np.sort(rng.choice(points.shape[0], size=int(maximum), replace=False))
    return points[selected]


def nearest_grid_values(grid, voxel_points):
    indices = np.rint(voxel_points).astype(np.int64)
    for axis, size in enumerate(grid.shape):
        indices[:, axis] = np.clip(indices[:, axis], 0, size - 1)
    return grid[tuple(indices[:, axis] for axis in range(indices.shape[1]))]


def dice(mask_a, mask_b):
    mask_a = np.asarray(mask_a, dtype=bool)
    mask_b = np.asarray(mask_b, dtype=bool)
    denominator = int(mask_a.sum() + mask_b.sum())
    return 1.0 if denominator == 0 else 2.0 * np.logical_and(mask_a, mask_b).sum() / denominator


def load_label_trajectory(path, source_label, expected_states):
    data = np.asarray(nib.load(path).get_fdata(), dtype=np.int16)
    if data.ndim != 4:
        raise ValueError("Expected propagated labels [T,X,Y,Z], got %s." % (data.shape,))
    if data.shape[0] == expected_states - 1:
        data = np.concatenate([source_label[None], data], axis=0)
    elif data.shape[0] != expected_states:
        raise ValueError(
            "Label trajectory has %d frames but PointODE has %d states. "
            "Expected either T or T-1 labels." % (data.shape[0], expected_states)
        )
    return data


def infer_apex_base(source_label, myo_label, lv_label):
    cardiac = np.logical_or(source_label == int(myo_label), source_label == int(lv_label))
    support = np.flatnonzero(np.any(cardiac, axis=(0, 1)))
    if support.size < 2:
        return 0, max(1, source_label.shape[2] - 1)
    low, high = int(support[0]), int(support[-1])
    low_area = int(cardiac[:, :, low].sum())
    high_area = int(cardiac[:, :, high].sum())
    return (low, high) if low_area <= high_area else (high, low)


def longitudinal_fraction(z, apex_z, base_z):
    denominator = float(base_z - apex_z)
    if abs(denominator) < 1e-8:
        return np.zeros_like(z, dtype=np.float64)
    return np.clip((np.asarray(z, dtype=np.float64) - apex_z) / denominator, 0.0, 1.0)


def slice_centroids(mask, fallback):
    centroids = np.zeros((mask.shape[2], 2), dtype=np.float64)
    valid = np.zeros(mask.shape[2], dtype=bool)
    for z in range(mask.shape[2]):
        coordinates = np.argwhere(mask[:, :, z])
        if coordinates.size:
            centroids[z] = coordinates.mean(axis=0)
            valid[z] = True
    known = np.flatnonzero(valid)
    if not known.size:
        centroids[:] = fallback
        return centroids
    for axis in range(2):
        centroids[:, axis] = np.interp(
            np.arange(mask.shape[2]), known, centroids[known, axis]
        )
    return centroids


def cardiac_bases(voxel_points, source_label, spacing, lv_label, apex_z, base_z):
    lv = source_label == int(lv_label)
    fallback = np.asarray(source_label.shape[:2], dtype=np.float64) * 0.5
    centers = slice_centroids(lv, fallback)
    z_index = np.clip(np.rint(voxel_points[:, 2]).astype(int), 0, source_label.shape[2] - 1)
    radial = np.zeros((voxel_points.shape[0], 3), dtype=np.float64)
    radial[:, :2] = (voxel_points[:, :2] - centers[z_index]) * np.asarray(spacing[:2])
    radial_norm = np.linalg.norm(radial, axis=1, keepdims=True)
    radial_norm[radial_norm < 1e-8] = 1.0
    radial /= radial_norm
    longitudinal = np.zeros_like(radial)
    longitudinal[:, 2] = 1.0 if base_z >= apex_z else -1.0
    circumferential = np.cross(longitudinal, radial)
    circumferential /= np.maximum(
        np.linalg.norm(circumferential, axis=1, keepdims=True), 1e-8
    )
    return radial, circumferential, longitudinal, centers


def assign_myo_regions(voxel_points, centers, apex_z, base_z):
    z = voxel_points[:, 2]
    z_index = np.clip(np.rint(z).astype(int), 0, centers.shape[0] - 1)
    fraction = longitudinal_fraction(z, apex_z, base_z)
    delta = voxel_points[:, :2] - centers[z_index]
    angle = np.mod(np.arctan2(delta[:, 1], delta[:, 0]), 2.0 * np.pi)
    names = []
    ids = np.empty(voxel_points.shape[0], dtype=np.int16)
    for index, (value, theta) in enumerate(zip(fraction, angle)):
        if value < 0.35:
            level, count, offset = "apical", 4, 12
        elif value < 0.70:
            level, count, offset = "mid", 6, 6
        else:
            level, count, offset = "basal", 6, 0
        sector = min(int(theta / (2.0 * np.pi) * count), count - 1)
        ids[index] = offset + sector
        names.append("%s_%02d" % (level, sector + 1))
    return ids, np.asarray(names, dtype="U24")


def assign_rv_regions(
        voxel_points, source_label, centers, apex_z, base_z, spacing, rv_label=1):
    """Geometry-only ACDC proxies for the four DENSE RV regions.

    ACDC labels do not contain the supraventricular crest or moderator-band
    landmarks. Basal inflow/outflow are consequently explicitly named proxies.
    """
    fraction = longitudinal_fraction(voxel_points[:, 2], apex_z, base_z)
    rv = source_label == int(rv_label)
    fallback = np.asarray(source_label.shape[:2], dtype=np.float64) * 0.5
    rv_centers = slice_centroids(rv, fallback)
    z_index = np.clip(np.rint(voxel_points[:, 2]).astype(int), 0, source_label.shape[2] - 1)
    rv_center = rv_centers[z_index]
    lv_center = centers[z_index]
    septal_axis = (rv_center - lv_center) * np.asarray(spacing[:2])
    tangent = np.stack([-septal_axis[:, 1], septal_axis[:, 0]], axis=1)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-8)
    side = np.sum(
        (voxel_points[:, :2] - rv_center) * np.asarray(spacing[:2]) * tangent,
        axis=1,
    )
    ids = np.empty(voxel_points.shape[0], dtype=np.int16)
    names = np.empty(voxel_points.shape[0], dtype="U24")
    apex = fraction < 0.30
    mid = np.logical_and(fraction >= 0.30, fraction < 0.70)
    basal = fraction >= 0.70
    ids[apex], names[apex] = 3, "apex"
    ids[mid], names[mid] = 2, "mid"
    inflow = np.logical_and(basal, side < 0)
    outflow = np.logical_and(basal, side >= 0)
    ids[inflow], names[inflow] = 0, "inflow_proxy"
    ids[outflow], names[outflow] = 1, "outflow_proxy"
    return ids, names, rv_centers


def fit_local_deformation(reference, deformed_states, neighbors=32, regularization=1e-3):
    count = reference.shape[0]
    frames = deformed_states.shape[0]
    k = min(max(4, int(neighbors)), count)
    distances, indices = cKDTree(reference).query(reference, k=k)
    if k == 1:
        distances = distances[:, None]
        indices = indices[:, None]
    gradients = np.zeros((frames, count, 3, 3), dtype=np.float64)
    residuals = np.zeros((frames, count), dtype=np.float64)
    conditions = np.zeros(count, dtype=np.float64)
    identity = np.eye(3, dtype=np.float64)
    for point in range(count):
        neighbor_index = np.asarray(indices[point]).reshape(-1)
        x = reference[neighbor_index] - reference[point]
        radius = max(float(np.max(np.linalg.norm(x, axis=1))), 1e-6)
        bandwidth = max(float(np.median(np.asarray(distances[point]).reshape(-1)[1:])), 1e-6)
        weights = np.exp(-0.5 * (np.linalg.norm(x, axis=1) / bandwidth) ** 2)
        weighted_x = x * weights[:, None]
        normal = x.T @ weighted_x
        ridge = float(regularization) * max(float(np.trace(normal)) / 3.0, 1e-8)
        system = normal + ridge * identity
        conditions[point] = np.linalg.cond(system)
        for frame in range(frames):
            y = deformed_states[frame, neighbor_index] - deformed_states[frame, point]
            rhs = x.T @ (y * weights[:, None]) + ridge * identity
            try:
                gradient_t = np.linalg.solve(system, rhs)
            except np.linalg.LinAlgError:
                gradient_t = np.linalg.pinv(system) @ rhs
            gradient = gradient_t.T
            gradients[frame, point] = gradient
            prediction = x @ gradient.T
            residuals[frame, point] = np.sqrt(
                np.sum(weights[:, None] * (y - prediction) ** 2)
                / max(3.0 * weights.sum(), 1e-8)
            ) / radius
    return gradients, residuals, conditions


def fit_surface_strain(reference, deformed_states, inward_normals, neighbors=24, regularization=1e-3):
    count = reference.shape[0]
    frames = deformed_states.shape[0]
    k = min(max(4, int(neighbors)), count)
    distances, indices = cKDTree(reference).query(reference, k=k)
    principal = np.zeros((frames, count, 2), dtype=np.float64)
    area_strain = np.zeros((frames, count), dtype=np.float64)
    residuals = np.zeros((frames, count), dtype=np.float64)
    identity2 = np.eye(2, dtype=np.float64)
    for point in range(count):
        normal = inward_normals[point]
        helper = np.asarray([0.0, 0.0, 1.0])
        if abs(np.dot(normal, helper)) > 0.9:
            helper = np.asarray([0.0, 1.0, 0.0])
        tangent_1 = np.cross(normal, helper)
        tangent_1 /= max(np.linalg.norm(tangent_1), 1e-8)
        tangent_2 = np.cross(normal, tangent_1)
        tangent_2 /= max(np.linalg.norm(tangent_2), 1e-8)
        basis = np.stack([tangent_1, tangent_2], axis=1)
        neighbor_index = np.asarray(indices[point]).reshape(-1)
        x3 = reference[neighbor_index] - reference[point]
        x2 = x3 @ basis
        radius = max(float(np.max(np.linalg.norm(x3, axis=1))), 1e-6)
        bandwidth = max(float(np.median(np.asarray(distances[point]).reshape(-1)[1:])), 1e-6)
        weights = np.exp(-0.5 * (np.linalg.norm(x3, axis=1) / bandwidth) ** 2)
        normal_matrix = x2.T @ (x2 * weights[:, None])
        ridge = float(regularization) * max(float(np.trace(normal_matrix)) / 2.0, 1e-8)
        system = normal_matrix + ridge * identity2
        reference_map = basis.T
        for frame in range(frames):
            y3 = deformed_states[frame, neighbor_index] - deformed_states[frame, point]
            rhs = x2.T @ (y3 * weights[:, None]) + ridge * reference_map
            try:
                mapping = np.linalg.solve(system, rhs)
            except np.linalg.LinAlgError:
                mapping = np.linalg.pinv(system) @ rhs
            metric = mapping @ mapping.T
            strain = 0.5 * (metric - identity2)
            principal[frame, point] = np.linalg.eigvalsh(strain)
            area_strain[frame, point] = np.sqrt(max(np.linalg.det(metric), 0.0)) - 1.0
            prediction = x2 @ mapping
            residuals[frame, point] = np.sqrt(
                np.sum(weights[:, None] * (y3 - prediction) ** 2)
                / max(3.0 * weights.sum(), 1e-8)
            ) / radius
    return principal, area_strain, residuals


def anatomical_confidence(label_trajectory, states_voxel, expected_labels, spacing, sigma_mm):
    frames, points = states_voxel.shape[:2]
    confidence = np.zeros((frames, points), dtype=np.float64)
    unique_labels = np.unique(expected_labels[expected_labels > 0])
    for frame in range(frames):
        current = label_trajectory[frame]
        for label in unique_labels:
            point_mask = expected_labels == label
            anatomy = current == int(label)
            if not np.any(anatomy):
                continue
            distance = ndimage.distance_transform_edt(~anatomy, sampling=spacing)
            point_distance = nearest_grid_values(distance, states_voxel[frame, point_mask])
            confidence[frame, point_mask] = np.exp(
                -0.5 * (point_distance / max(float(sigma_mm), 1e-6)) ** 2
            )
    return confidence


def weighted_mean(values, weights):
    valid = np.logical_and(np.isfinite(values), np.isfinite(weights))
    valid = np.logical_and(valid, weights > 0)
    if not np.any(valid):
        return float("nan")
    return float(np.sum(values[valid] * weights[valid]) / np.sum(weights[valid]))


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def topology_qc_rows(
        selected_indices, cycle_fraction, label_trajectory, anatomical,
        myo_indices, rv_indices, determinants, rv_label, myo_label, lv_label):
    rows = []
    contact_structure = ndimage.generate_binary_structure(3, 1)
    for frame, label_map in enumerate(label_trajectory):
        rv = label_map == int(rv_label)
        myo = label_map == int(myo_label)
        lv = label_map == int(lv_label)
        rows.append({
            "local_index": frame,
            "original_frame_index": int(selected_indices[frame]),
            "cycle_fraction": float(cycle_fraction[frame]),
            "rv_components": int(ndimage.label(rv)[1]),
            "myo_components": int(ndimage.label(myo)[1]),
            "lv_components": int(ndimage.label(lv)[1]),
            "rv_myo_contact_voxels": int(np.logical_and(
                ndimage.binary_dilation(rv, structure=contact_structure), myo
            ).sum()),
            "rv_volume_voxels": int(rv.sum()),
            "myo_volume_voxels": int(myo.sum()),
            "lv_volume_voxels": int(lv.sum()),
            "rv_mean_anatomy_confidence": float(np.mean(anatomical[frame, rv_indices])),
            "myo_mean_anatomy_confidence": float(np.mean(anatomical[frame, myo_indices])),
            "myo_negative_jacobian_fraction": float(np.mean(determinants[frame] <= 0)),
        })
    return rows


def aggregate_rv(
        selected_indices, cycle_fraction, es_local, region_names, confidence,
        inward, principal, area_strain, residuals, min_confidence):
    rows = []
    for frame in range(len(selected_indices)):
        for region in sorted(np.unique(region_names)):
            mask = region_names == region
            weights = confidence[frame, mask] * np.exp(-residuals[frame, mask] ** 2)
            weights[weights < min_confidence] = 0.0
            rows.append({
                "local_index": frame,
                "original_frame_index": int(selected_indices[frame]),
                "cycle_fraction": float(cycle_fraction[frame]),
                "phase": "ED_to_ES" if frame <= es_local else "ES_to_ED",
                "region": str(region),
                "n_points": int(mask.sum()),
                "effective_points": int(np.sum(weights > 0)),
                "mean_confidence": float(np.mean(confidence[frame, mask])),
                "inward_displacement_mm": weighted_mean(inward[frame, mask], weights),
                "principal_strain_min": weighted_mean(principal[frame, mask, 0], weights),
                "principal_strain_max": weighted_mean(principal[frame, mask, 1], weights),
                "area_strain": weighted_mean(area_strain[frame, mask], weights),
                "fit_residual": weighted_mean(residuals[frame, mask], weights),
            })
    return rows


def aggregate_myo(
        selected_indices, cycle_fraction, es_local, region_names, confidence,
        strains, principals, determinants, residuals, conditions, min_confidence):
    rows = []
    for frame in range(len(selected_indices)):
        for region in sorted(np.unique(region_names)):
            mask = region_names == region
            valid_jacobian = determinants[frame, mask] > 0
            weights = confidence[frame, mask] * np.exp(-residuals[frame, mask] ** 2)
            weights *= valid_jacobian
            weights[weights < min_confidence] = 0.0
            rows.append({
                "local_index": frame,
                "original_frame_index": int(selected_indices[frame]),
                "cycle_fraction": float(cycle_fraction[frame]),
                "phase": "ED_to_ES" if frame <= es_local else "ES_to_ED",
                "region": str(region),
                "n_points": int(mask.sum()),
                "effective_points": int(np.sum(weights > 0)),
                "mean_confidence": float(np.mean(confidence[frame, mask])),
                "radial_strain": weighted_mean(strains[frame, mask, 0], weights),
                "circumferential_strain": weighted_mean(strains[frame, mask, 1], weights),
                "longitudinal_strain": weighted_mean(strains[frame, mask, 2], weights),
                "principal_strain_min": weighted_mean(principals[frame, mask, 0], weights),
                "principal_strain_max": weighted_mean(principals[frame, mask, 2], weights),
                "mean_jacobian": weighted_mean(determinants[frame, mask], weights),
                "negative_jacobian_fraction": float(np.mean(~valid_jacobian)),
                "fit_residual": weighted_mean(residuals[frame, mask], weights),
                "median_condition_number": float(np.median(conditions[mask])),
            })
    return rows


def extract_time_to_peak(rows, structure, peak_samples):
    configuration = {
        "RV": {
            "inward_displacement_mm": "max",
            "principal_strain_min": "min",
            "area_strain": "min",
        },
        "MYO": {
            "radial_strain": "max",
            "circumferential_strain": "min",
            "longitudinal_strain": "min",
        },
    }[structure]
    output = []
    for region in sorted({row["region"] for row in rows}):
        regional = [row for row in rows if row["region"] == region]
        x = np.asarray([row["cycle_fraction"] for row in regional], dtype=np.float64)
        for metric, direction in configuration.items():
            y = np.asarray([row[metric] for row in regional], dtype=np.float64)
            valid = np.isfinite(y)
            if valid.sum() < 2:
                continue
            dense_x = np.linspace(float(x[valid][0]), float(x[valid][-1]), int(peak_samples))
            dense_y = PchipInterpolator(x[valid], y[valid])(dense_x)
            peak_index = int(np.nanargmax(dense_y) if direction == "max" else np.nanargmin(dense_y))
            nearest = int(np.argmin(np.abs(x - dense_x[peak_index])))
            output.append({
                "structure": structure,
                "region": region,
                "metric": metric,
                "peak_value": float(dense_y[peak_index]),
                "time_to_peak_cycle_fraction": float(dense_x[peak_index]),
                "time_to_peak_percent": float(100.0 * dense_x[peak_index]),
                "nearest_local_index": int(regional[nearest]["local_index"]),
                "nearest_original_frame_index": int(regional[nearest]["original_frame_index"]),
                "phase": regional[nearest]["phase"],
            })
    return output


def plot_curves(output_path, rv_rows, myo_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    panels = [
        (axes[0, 0], rv_rows, "inward_displacement_mm", "RV inward motion", "mm"),
        (axes[0, 1], rv_rows, "area_strain", "RV surface area strain", "strain"),
        (axes[1, 0], myo_rows, "circumferential_strain", "MYO circumferential strain", "strain"),
        (axes[1, 1], myo_rows, "radial_strain", "MYO radial strain", "strain"),
    ]
    for axis, rows, metric, title, ylabel in panels:
        for region in sorted({row["region"] for row in rows}):
            regional = [row for row in rows if row["region"] == region]
            axis.plot(
                [100.0 * row["cycle_fraction"] for row in regional],
                [row[metric] for row in regional],
                label=region,
                linewidth=1.4,
            )
        axis.axhline(0.0, color="black", linewidth=0.7)
        axis.set(title=title, xlabel="Cardiac cycle (%)", ylabel=ylabel)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7, ncol=2)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def analyze(config):
    os.makedirs(config.output_dir, exist_ok=True)
    with np.load(config.sequence_npz, allow_pickle=False) as sequence_data:
        labels = np.asarray(sequence_data["labels"], dtype=np.int16)
        label_available = np.asarray(sequence_data["label_available"], dtype=bool)
        ed_index = int(sequence_data["ed_frame_index0"])
        es_index = int(sequence_data["es_frame_index0"])
        sequence_spacing = np.asarray(sequence_data["voxel_spacing"], dtype=np.float64)

    trajectory_path = os.path.join(config.result_dir, "pointcloud_trajectory.npz")
    with np.load(trajectory_path, allow_pickle=False) as trajectory:
        source_points = np.asarray(trajectory["source_points"], dtype=np.float64)
        states = np.asarray(trajectory["states"], dtype=np.float64)
        selected_indices = np.asarray(trajectory["selected_frame_indices"], dtype=np.int32)
        shape = tuple(int(value) for value in trajectory["spatial_shape"])
        spacing = np.asarray(
            trajectory["voxel_spacing"] if "voxel_spacing" in trajectory else sequence_spacing,
            dtype=np.float64,
        )

    if states.ndim != 3 or states.shape[2] != 3:
        raise ValueError("4D mechanics requires 3D PointODE states [T,N,3].")
    if selected_indices.shape[0] != states.shape[0]:
        raise ValueError("selected_frame_indices and states must have the same length.")
    if int(selected_indices[0]) != ed_index:
        raise ValueError("Mechanics trajectory must start at ED index %d." % ed_index)
    closed_cycle = int(selected_indices[-1]) == ed_index
    if not closed_cycle and not config.allow_open_cycle:
        raise ValueError(
            "Trajectory is not closed at ED. Re-run registration with --close_cycle, "
            "or pass --allow_open_cycle for partial exploratory output."
        )
    if not (0 <= ed_index < labels.shape[0] and label_available[ed_index]):
        raise ValueError("An ED label is required to define material anatomy and regions.")
    source_label = labels[ed_index]

    label_path = config.label_path
    if label_path is None:
        candidates = [
            os.path.join(config.result_dir, "final_labels_sequence.nii.gz"),
            os.path.join(config.result_dir, "gaussian_labels_sequence.nii.gz"),
            os.path.join(config.result_dir, "warped_labels_sequence.nii.gz"),
        ]
        label_path = next((path for path in candidates if os.path.exists(path)), None)
    if label_path is None or not os.path.exists(label_path):
        raise FileNotFoundError("No propagated label trajectory was found.")
    label_trajectory = load_label_trajectory(label_path, source_label, states.shape[0])

    particle_states_physical = normalized_to_physical(states, shape, spacing)
    particle_reference = particle_states_physical[0]
    structure = np.ones((3, 3, 1), dtype=bool)
    rv_mask = source_label == int(config.rv_label)
    rv_boundary = np.logical_and(
        rv_mask,
        ~ndimage.binary_erosion(rv_mask, structure=structure, border_value=0),
    )
    myo_voxel = deterministic_subsample(
        np.argwhere(source_label == int(config.myo_label)).astype(np.float64),
        config.max_myo_points,
        config.seed,
    )
    rv_voxel = deterministic_subsample(
        np.argwhere(rv_boundary).astype(np.float64),
        config.max_rv_points,
        config.seed + 1,
    )
    if myo_voxel.shape[0] < 8:
        raise ValueError("Too few MYO material voxels (%d)." % myo_voxel.shape[0])
    if rv_voxel.shape[0] < 8:
        raise ValueError("Too few RV surface voxels (%d)." % rv_voxel.shape[0])
    source_voxel = np.concatenate([myo_voxel, rv_voxel], axis=0)
    material_reference = source_voxel * spacing
    material_states, support_distance = interpolate_material_trajectory(
        particle_reference,
        particle_states_physical,
        material_reference,
        neighbors=config.material_neighbors,
    )
    states_voxel = material_states / spacing[None, None]
    sampled_labels = np.concatenate([
        np.full(myo_voxel.shape[0], int(config.myo_label), dtype=np.int16),
        np.full(rv_voxel.shape[0], int(config.rv_label), dtype=np.int16),
    ])
    support_confidence = np.exp(
        -0.5 * (support_distance / max(config.material_support_sigma_mm, 1e-6)) ** 2
    )

    apex_z, base_z = infer_apex_base(source_label, config.myo_label, config.lv_label)
    radial_all, circum_all, longitudinal_all, centers = cardiac_bases(
        source_voxel, source_label, spacing, config.lv_label, apex_z, base_z
    )
    anatomical = anatomical_confidence(
        label_trajectory, states_voxel, sampled_labels, spacing,
        sigma_mm=config.label_distance_sigma_mm,
    )
    anatomical *= support_confidence[None]

    myo_indices = np.arange(myo_voxel.shape[0], dtype=np.int64)
    rv_indices = np.arange(
        myo_voxel.shape[0], myo_voxel.shape[0] + rv_voxel.shape[0], dtype=np.int64
    )

    myo_reference = material_states[0, myo_indices]
    myo_states = material_states[:, myo_indices]
    gradients, myo_residuals, conditions = fit_local_deformation(
        myo_reference, myo_states,
        neighbors=config.myo_neighbors,
        regularization=config.regularization,
    )
    strain_tensor = 0.5 * (
        np.einsum("tnji,tnjk->tnik", gradients, gradients)
        - np.eye(3, dtype=np.float64)[None, None]
    )
    determinants = np.linalg.det(gradients)
    principal_myo = np.linalg.eigvalsh(strain_tensor)
    bases = [radial_all[myo_indices], circum_all[myo_indices], longitudinal_all[myo_indices]]
    directional_strain = np.stack([
        np.einsum("ni,tnij,nj->tn", basis, strain_tensor, basis)
        for basis in bases
    ], axis=2)
    _, myo_region_names = assign_myo_regions(
        source_voxel[myo_indices], centers, apex_z, base_z
    )

    rv_reference = material_states[0, rv_indices]
    rv_states = material_states[:, rv_indices]
    rv_centroid_voxel = slice_centroids(
        rv_mask, np.asarray(source_label.shape[:2], dtype=np.float64) * 0.5
    )
    rv_z = np.clip(
        np.rint(source_voxel[rv_indices, 2]).astype(int), 0, source_label.shape[2] - 1
    )
    inward_normals = np.zeros((rv_indices.size, 3), dtype=np.float64)
    inward_normals[:, :2] = (
        rv_centroid_voxel[rv_z] - source_voxel[rv_indices, :2]
    ) * spacing[:2]
    norm = np.linalg.norm(inward_normals, axis=1, keepdims=True)
    fallback = norm[:, 0] < 1e-8
    inward_normals[fallback, 0] = 1.0
    norm = np.linalg.norm(inward_normals, axis=1, keepdims=True)
    inward_normals /= np.maximum(norm, 1e-8)
    rv_principal, rv_area_strain, rv_residuals = fit_surface_strain(
        rv_reference, rv_states, inward_normals,
        neighbors=config.rv_neighbors,
        regularization=config.regularization,
    )
    rv_inward = np.einsum(
        "tni,ni->tn", rv_states - rv_reference[None], inward_normals
    )
    _, rv_region_names, _ = assign_rv_regions(
        source_voxel[rv_indices], source_label, centers, apex_z, base_z, spacing,
        rv_label=config.rv_label,
    )

    cycle_fraction = np.linspace(0.0, 1.0, states.shape[0])
    es_matches = np.flatnonzero(selected_indices == es_index)
    es_local = int(es_matches[0]) if es_matches.size else int(np.argmin(np.abs(cycle_fraction - 0.5)))
    rv_rows = aggregate_rv(
        selected_indices, cycle_fraction, es_local, rv_region_names,
        anatomical[:, rv_indices], rv_inward, rv_principal, rv_area_strain,
        rv_residuals, config.min_confidence,
    )
    myo_rows = aggregate_myo(
        selected_indices, cycle_fraction, es_local, myo_region_names,
        anatomical[:, myo_indices], directional_strain, principal_myo,
        determinants, myo_residuals, conditions, config.min_confidence,
    )
    rv_path = os.path.join(config.output_dir, "rv_regional_mechanics.csv")
    myo_path = os.path.join(config.output_dir, "myo_sector_strain.csv")
    write_csv(rv_path, rv_rows, list(rv_rows[0].keys()))
    write_csv(myo_path, myo_rows, list(myo_rows[0].keys()))

    qc_rows = topology_qc_rows(
        selected_indices, cycle_fraction, label_trajectory, anatomical,
        myo_indices, rv_indices, determinants,
        config.rv_label, config.myo_label, config.lv_label,
    )
    qc_path = os.path.join(config.output_dir, "mechanics_qc.csv")
    write_csv(qc_path, qc_rows, list(qc_rows[0].keys()))

    peak_rows = extract_time_to_peak(rv_rows, "RV", config.peak_samples)
    peak_rows += extract_time_to_peak(myo_rows, "MYO", config.peak_samples)
    peak_path = os.path.join(config.output_dir, "time_to_peak.csv")
    write_csv(peak_path, peak_rows, list(peak_rows[0].keys()))

    closure_distance = np.linalg.norm(material_states[-1] - material_states[0], axis=1)
    particle_closure = np.linalg.norm(
        particle_states_physical[-1] - particle_states_physical[0], axis=1
    )
    voxel_volume = float(np.prod(spacing))
    closure = {
        "closed_cycle": bool(closed_cycle),
        "ed_original_frame_index": int(ed_index),
        "es_original_frame_index": int(es_index),
        "states": int(states.shape[0]),
        "point_closure_mean_mm": float(np.mean(closure_distance)),
        "point_closure_p95_mm": float(np.percentile(closure_distance, 95)),
        "particle_closure_mean_mm": float(np.mean(particle_closure)),
        "particle_closure_p95_mm": float(np.percentile(particle_closure, 95)),
        "rv_point_closure_mean_mm": float(np.mean(closure_distance[rv_indices])),
        "myo_point_closure_mean_mm": float(np.mean(closure_distance[myo_indices])),
        "myo_residual_radial_strain_abs": float(np.nanmean(np.abs(directional_strain[-1, :, 0]))),
        "myo_residual_circumferential_strain_abs": float(np.nanmean(np.abs(directional_strain[-1, :, 1]))),
        "myo_residual_longitudinal_strain_abs": float(np.nanmean(np.abs(directional_strain[-1, :, 2]))),
        "myo_final_negative_jacobian_fraction": float(np.mean(determinants[-1] <= 0)),
    }
    for label, name in (
            (config.rv_label, "rv"), (config.myo_label, "myo"), (config.lv_label, "lv")):
        initial = source_label == int(label)
        final = label_trajectory[-1] == int(label)
        initial_volume = float(initial.sum() * voxel_volume)
        final_volume = float(final.sum() * voxel_volume)
        closure["%s_label_cycle_dice" % name] = float(dice(initial, final))
        closure["%s_ed_volume_mm3" % name] = initial_volume
        closure["%s_final_volume_mm3" % name] = final_volume
        closure["%s_volume_recovery_error_fraction" % name] = float(
            abs(final_volume - initial_volume) / max(initial_volume, 1e-8)
        )
    closure_path = os.path.join(config.output_dir, "cycle_recovery_metrics.csv")
    write_csv(closure_path, [closure], list(closure.keys()))

    np.savez_compressed(
        os.path.join(config.output_dir, "material_mechanics_4d.npz"),
        selected_frame_indices=selected_indices,
        cycle_fraction=cycle_fraction.astype(np.float32),
        material_point_ids=np.arange(material_reference.shape[0], dtype=np.int32),
        material_reference_voxel=source_voxel.astype(np.float32),
        material_reference_mm=material_reference.astype(np.float32),
        source_sample_labels=sampled_labels,
        states_physical_mm=material_states.astype(np.float32),
        particle_support_distance_mm=support_distance.astype(np.float32),
        anatomy_confidence=anatomical.astype(np.float32),
        rv_point_indices=rv_indices.astype(np.int32),
        rv_region_names=rv_region_names,
        rv_inward_displacement_mm=rv_inward.astype(np.float32),
        rv_principal_surface_strain=rv_principal.astype(np.float32),
        rv_area_strain=rv_area_strain.astype(np.float32),
        myo_point_indices=myo_indices.astype(np.int32),
        myo_region_names=myo_region_names,
        myo_directional_strain=directional_strain.astype(np.float32),
        myo_principal_strain=principal_myo.astype(np.float32),
        myo_deformation_gradient=gradients.astype(np.float32),
        myo_jacobian=determinants.astype(np.float32),
    )
    summary = {
        "trajectory": trajectory_path,
        "propagated_labels": label_path,
        "rv_region_definition": (
            "ACDC geometry proxies: apex, mid, inflow_proxy, outflow_proxy; "
            "true inflow/outflow landmarks are unavailable in the masks"
        ),
        "myo_region_definition": "fixed ED short-axis numeric sectors: basal 6, mid 6, apical 4",
        "strain_reference": "ED Green-Lagrange strain from forward material trajectory",
        "closure": closure,
    }
    with open(os.path.join(config.output_dir, "mechanics_summary.json"), "w") as stream:
        json.dump(summary, stream, indent=2)
    if not config.no_plot:
        plot_curves(
            os.path.join(config.output_dir, "mechanics_curves.png"), rv_rows, myo_rows
        )
    print("RV mechanics:", rv_path)
    print("MYO strain:", myo_path)
    print("Time-to-peak:", peak_path)
    print("Cycle recovery:", closure_path)
    print("Mechanics QC:", qc_path)
    print("Point closure mean: %.4f mm" % closure["point_closure_mean_mm"])
    return summary


def build_parser():
    parser = argparse.ArgumentParser(
        description="Compute full-cycle 4D RV mechanics and MYO strain from PointODE."
    )
    parser.add_argument("--sequence_npz", required=True)
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--label_path", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--rv_label", type=int, default=1)
    parser.add_argument("--myo_label", type=int, default=2)
    parser.add_argument("--lv_label", type=int, default=3)
    parser.add_argument("--myo_neighbors", type=int, default=32)
    parser.add_argument("--rv_neighbors", type=int, default=24)
    parser.add_argument("--material_neighbors", type=int, default=8)
    parser.add_argument("--material_support_sigma_mm", type=float, default=5.0)
    parser.add_argument(
        "--max_myo_points", type=int, default=0,
        help="Maximum ED MYO material voxels; 0 keeps every voxel.",
    )
    parser.add_argument(
        "--max_rv_points", type=int, default=0,
        help="Maximum ED RV surface voxels; 0 keeps every boundary voxel.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--regularization", type=float, default=1e-3)
    parser.add_argument("--label_distance_sigma_mm", type=float, default=2.5)
    parser.add_argument("--min_confidence", type=float, default=0.05)
    parser.add_argument("--peak_samples", type=int, default=1001)
    parser.add_argument("--allow_open_cycle", action="store_true")
    parser.add_argument("--no_plot", action="store_true")
    return parser


if __name__ == "__main__":
    analyze(build_parser().parse_args())
