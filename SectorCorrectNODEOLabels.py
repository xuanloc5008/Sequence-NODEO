"""Topology-aware sector correction for NODEO-propagated ACDC labels.

Workflow (independently for every 2-D slice of every 3-D frame):

1. Measure label topology with Betti numbers.
2. Divide the myocardium around its own centroid into ``n_sectors``.
3. Integrate myocardium area in every sector.
4. Slide a circular window of ``window_size`` sectors over the complete area
   profile. Every sector is interpolated; there is no outlier classification.
5. Reconstruct the myocardium without using RV or LV as constraints.
6. Smooth the inner and outer Myo contours and fill the complete central
   cavity with LV.
7. Protect Myo/LV, propagate corrected RV from frame t-1 to t through the
   relative NODEO deformation, and fuse it with spatially supported raw RV.
   When fields are unavailable, use a Myo/LV anchor-affine propagation.
8. Restrict remaining RV repair to a narrow corridor, validate topology and
   temporal consistency, then write labels in RV -> LV -> Myo order so Myo
   wins every intersection.

The topology result is diagnostic. It never gates sector interpolation.
"""

import argparse
import csv
import glob
import os
from collections import deque

import nibabel as nib
import numpy as np
from scipy import ndimage

from LabelSliceSupport import restrict_labels_to_slices


RV_LABEL = 1
MYO_LABEL = 2
LV_LABEL = 3

FG8 = np.ones((3, 3), dtype=bool)
BG4 = np.asarray([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


def disk(radius):
    yy, xx = np.ogrid[-int(radius):int(radius) + 1, -int(radius):int(radius) + 1]
    return (xx * xx + yy * yy) <= int(radius) ** 2


def betti(mask):
    """Return (beta_0, beta_1) using foreground-8/background-4 connectivity."""
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return 0, 0
    _, beta0 = ndimage.label(mask, structure=FG8)
    bg_labels, bg_count = ndimage.label(~mask, structure=BG4)
    border_ids = set(np.unique(bg_labels[0, :]).tolist())
    border_ids.update(np.unique(bg_labels[-1, :]).tolist())
    border_ids.update(np.unique(bg_labels[:, 0]).tolist())
    border_ids.update(np.unique(bg_labels[:, -1]).tolist())
    beta1 = sum(
        1 for label_id in range(1, bg_count + 1)
        if label_id not in border_ids
    )
    return int(beta0), int(beta1)


def topology_metrics(label_slice):
    rv = label_slice == RV_LABEL
    myo = label_slice == MYO_LABEL
    lv = label_slice == LV_LABEL
    epi = np.logical_or(myo, lv)
    rv_betti = betti(rv)
    myo_betti = betti(myo)
    lv_betti = betti(lv)
    epi_betti = betti(epi)
    return {
        "rv_betti0": rv_betti[0],
        "rv_betti1": rv_betti[1],
        "myo_betti0": myo_betti[0],
        "myo_betti1": myo_betti[1],
        "lv_betti0": lv_betti[0],
        "lv_betti1": lv_betti[1],
        "epi_betti0": epi_betti[0],
        "epi_betti1": epi_betti[1],
    }


def topology_ok(metrics):
    """Return Myo topology status: empty, one apical disk, or one mid-ventricular ring."""
    return (
        metrics["myo_betti0"],
        metrics["myo_betti1"],
    ) in ((0, 0), (1, 0), (1, 1))


def rv_topology_ok(metrics):
    """RV is valid when empty or one connected region without holes."""
    return (
        metrics["rv_betti0"],
        metrics["rv_betti1"],
    ) in ((0, 0), (1, 0))


def centroid(mask):
    if not np.any(mask):
        return np.asarray([np.nan, np.nan], dtype=np.float64)
    return np.asarray(ndimage.center_of_mass(mask), dtype=np.float64)


def main_component(mask, reference=None):
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return np.zeros_like(mask, dtype=bool)
    labels, count = ndimage.label(mask, structure=FG8)
    best_id = 0
    best_score = (-1, -1)
    for label_id in range(1, count + 1):
        component = labels == label_id
        overlap = (
            int(np.logical_and(component, reference).sum())
            if reference is not None and np.any(reference)
            else 0
        )
        score = (overlap, int(component.sum()))
        if score > best_score:
            best_id = label_id
            best_score = score
    return labels == best_id


def mask_iou(mask_a, mask_b):
    intersection = int(np.logical_and(mask_a, mask_b).sum())
    union = int(np.logical_or(mask_a, mask_b).sum())
    return float(intersection) / float(union) if union > 0 else 1.0


def mask_centroid_shift(mask_a, mask_b):
    if not np.any(mask_a) or not np.any(mask_b):
        return np.inf
    center_a = centroid(mask_a)
    center_b = centroid(mask_b)
    return float(np.linalg.norm(center_a - center_b))


def select_rv_primary_component(rv_mask, original_rv, neighbor_reference=None):
    """Choose the RV component best supported by raw and neighboring labels."""
    rv_mask = np.asarray(rv_mask, dtype=bool)
    labels, count = ndimage.label(rv_mask, structure=FG8)
    if count == 0:
        return np.zeros_like(rv_mask, dtype=bool)
    reference_support = None
    if neighbor_reference is not None and np.any(neighbor_reference):
        reference_support = ndimage.binary_dilation(
            neighbor_reference,
            structure=disk(2),
        )
    best_id = 0
    best_score = (-1, -1, -1)
    for label_id in range(1, count + 1):
        component = labels == label_id
        neighbor_overlap = (
            int(np.logical_and(component, reference_support).sum())
            if reference_support is not None
            else 0
        )
        raw_overlap = int(np.logical_and(component, original_rv).sum())
        score = (neighbor_overlap, raw_overlap, int(component.sum()))
        if score > best_score:
            best_id = label_id
            best_score = score
    return labels == best_id


def repair_cavity(mask, reference=None):
    repaired = main_component(mask, reference=reference)
    return ndimage.binary_fill_holes(repaired, structure=BG4).astype(bool)


def constrained_shortest_path(start_mask, target_mask, allowed_mask, max_steps):
    """Find an 8-connected shortest path without entering protected pixels."""
    start_mask = np.asarray(start_mask, dtype=bool)
    target_mask = np.asarray(target_mask, dtype=bool)
    allowed_mask = np.asarray(allowed_mask, dtype=bool)
    if not np.any(start_mask) or not np.any(target_mask):
        return None

    height, width = start_mask.shape
    distance = np.full((height, width), -1, dtype=np.int32)
    previous = np.full(height * width, -1, dtype=np.int32)
    queue = deque()
    for row, col in np.argwhere(np.logical_and(start_mask, allowed_mask)):
        distance[row, col] = 0
        previous[row * width + col] = -2
        queue.append((int(row), int(col)))

    endpoint = None
    neighbors = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1), (0, 1),
        (1, -1), (1, 0), (1, 1),
    )
    while queue:
        row, col = queue.popleft()
        if target_mask[row, col]:
            endpoint = (row, col)
            break
        if distance[row, col] >= int(max_steps):
            continue
        for delta_row, delta_col in neighbors:
            next_row = row + delta_row
            next_col = col + delta_col
            if (
                    next_row < 0
                    or next_row >= height
                    or next_col < 0
                    or next_col >= width
                    or not allowed_mask[next_row, next_col]
                    or distance[next_row, next_col] >= 0):
                continue
            distance[next_row, next_col] = distance[row, col] + 1
            previous[next_row * width + next_col] = row * width + col
            queue.append((next_row, next_col))

    if endpoint is None:
        return None

    path = np.zeros_like(start_mask, dtype=bool)
    flat_index = endpoint[0] * width + endpoint[1]
    while flat_index >= 0:
        row, col = divmod(int(flat_index), width)
        path[row, col] = True
        flat_index = int(previous[flat_index])
        if flat_index == -2:
            break
    return path


def masks_touch(mask_a, mask_b):
    """Return whether two disjoint label masks share a 4-neighbor boundary."""
    mask_a = np.asarray(mask_a, dtype=bool)
    mask_b = np.asarray(mask_b, dtype=bool)
    if not np.any(mask_a) or not np.any(mask_b):
        return False
    return bool(np.any(np.logical_and(
        ndimage.binary_dilation(mask_a, structure=BG4), mask_b
    )))


def rv_myo_contact_pixels(rv_mask, myo_mask):
    """Count RV pixels sharing a 4-neighbor boundary with MYO."""
    rv_mask = np.asarray(rv_mask, dtype=bool)
    myo_mask = np.asarray(myo_mask, dtype=bool)
    contact_zone = np.logical_and(
        ndimage.binary_dilation(myo_mask, structure=BG4), ~myo_mask
    )
    return int(np.logical_and(rv_mask, contact_zone).sum())


def attach_rv_to_myo(
        rv_mask, myo_mask, lv_mask=None, max_gap=0,
        min_contact_pixels=8):
    """Connect RV to MYO and enforce a visible minimum shared boundary."""
    rv_mask = np.asarray(rv_mask, dtype=bool)
    myo_mask = np.asarray(myo_mask, dtype=bool)
    lv_mask = (
        np.zeros_like(rv_mask, dtype=bool)
        if lv_mask is None else np.asarray(lv_mask, dtype=bool)
    )
    if not np.any(rv_mask) or not np.any(myo_mask):
        return rv_mask.copy(), False, "missing_rv_or_myo"
    min_contact_pixels = max(1, int(min_contact_pixels))
    initial_contact = rv_myo_contact_pixels(rv_mask, myo_mask)
    if initial_contact >= min_contact_pixels:
        return rv_mask.copy(), False, "already_attached"

    target = np.logical_and(
        ndimage.binary_dilation(myo_mask, structure=BG4),
        ~(myo_mask | lv_mask),
    )
    allowed = ~(myo_mask | lv_mask)
    allowed = np.logical_or(allowed, rv_mask | target)
    max_steps = int(max_gap)
    if max_steps <= 0:
        max_steps = int(rv_mask.shape[0] * rv_mask.shape[1])
    attached = rv_mask.copy()
    if initial_contact == 0:
        bridge = constrained_shortest_path(
            rv_mask, target, allowed_mask=allowed, max_steps=max_steps
        )
        if bridge is None:
            return rv_mask.copy(), False, "attachment_path_not_found"
        attached = np.logical_or(attached, bridge)

    # Widen the contact locally along the MYO boundary. This avoids the old
    # one-pixel bridge that passed topology checks but still looked detached.
    while rv_myo_contact_pixels(attached, myo_mask) < min_contact_pixels:
        contact = np.logical_and(attached, target)
        frontier = np.logical_and(
            ndimage.binary_dilation(contact, structure=FG8), target
        )
        frontier = np.logical_and(frontier, ~attached)
        if not np.any(frontier):
            break
        attached = np.logical_or(attached, frontier)
    attached = np.logical_and(attached, ~(myo_mask | lv_mask))
    final_contact = rv_myo_contact_pixels(attached, myo_mask)
    if final_contact < min_contact_pixels:
        return rv_mask.copy(), False, "attachment_failed"
    return (
        attached,
        bool(np.any(attached != rv_mask)),
        "attached_to_myo_contact_%d" % final_contact,
    )


def connect_rv_fragments(
        rv_mask,
        original_rv,
        allowed_mask,
        neighbor_reference,
        closing_radius,
        max_connection_distance,
        corridor_radius,
        min_fragment_area):
    """Connect only locally supported RV fragments inside a narrow raw corridor."""
    rv_mask = np.logical_and(rv_mask, allowed_mask)
    labels, count = ndimage.label(rv_mask, structure=FG8)
    if count <= 1:
        return rv_mask

    primary = select_rv_primary_component(
        rv_mask,
        original_rv=original_rv,
        neighbor_reference=neighbor_reference,
    )
    connected = primary.copy()
    corridor_seed = np.logical_and(original_rv, allowed_mask)
    if not np.any(corridor_seed):
        corridor_seed = rv_mask
    raw_corridor = ndimage.binary_dilation(
        corridor_seed,
        structure=disk(corridor_radius),
    )
    corridor = np.logical_and(raw_corridor, allowed_mask)
    reference_support = None
    if neighbor_reference is not None and np.any(neighbor_reference):
        reference_support = ndimage.binary_dilation(
            neighbor_reference,
            structure=disk(corridor_radius),
        )
    fragment_ids = []
    for label_id in range(1, count + 1):
        fragment = labels == label_id
        if np.any(np.logical_and(fragment, primary)):
            continue
        fragment_ids.append((int(fragment.sum()), label_id))

    for fragment_area, label_id in sorted(fragment_ids, reverse=True):
        if fragment_area < int(min_fragment_area):
            continue
        fragment = labels == label_id
        if (
                reference_support is not None
                and not np.any(np.logical_and(fragment, reference_support))):
            continue
        path = constrained_shortest_path(
            connected,
            fragment,
            corridor,
            max_steps=max_connection_distance,
        )
        if path is not None:
            connected = np.logical_or(connected, fragment)
            connected = np.logical_or(connected, path)
    if closing_radius > 0:
        connected = np.logical_and(
            ndimage.binary_closing(
                connected,
                structure=disk(closing_radius),
            ),
            corridor,
        )
    return connected


def repair_rv_topology(
        rv_mask,
        original_rv,
        allowed_mask,
        neighbor_reference=None):
    """Keep the main RV component and fill holes without crossing Myo/LV."""
    repaired = select_rv_primary_component(
        np.logical_and(rv_mask, allowed_mask),
        original_rv=original_rv,
        neighbor_reference=neighbor_reference,
    )
    repaired = np.logical_and(
        ndimage.binary_fill_holes(repaired, structure=BG4),
        allowed_mask,
    )
    return select_rv_primary_component(
        repaired,
        original_rv=original_rv,
        neighbor_reference=neighbor_reference,
    )


def signed_distance(mask, pixel_spacing):
    """Negative inside, positive outside, and approximately zero on the RV contour."""
    sampling = tuple(float(value) for value in pixel_spacing)
    return (
        ndimage.distance_transform_edt(~mask, sampling=sampling)
        - ndimage.distance_transform_edt(mask, sampling=sampling)
    )


def smooth_rv_signed_distance(
        rv_mask,
        original_rv,
        allowed_mask,
        neighbor_reference,
        target_count,
        sigma,
        pixel_spacing,
        max_connection_distance,
        corridor_radius,
        min_fragment_area):
    """Smooth RV locally and tune its level-set threshold toward target area."""
    rv_mask = np.asarray(rv_mask, dtype=bool)
    if not np.any(rv_mask) or sigma <= 0:
        return rv_mask.copy(), int(rv_mask.sum())

    local_seed = np.logical_or(rv_mask, original_rv)
    local_roi = np.logical_and(
        ndimage.binary_dilation(
            local_seed,
            structure=disk(max(2, int(corridor_radius) + 2)),
        ),
        allowed_mask,
    )
    smooth_distance = ndimage.gaussian_filter(
        signed_distance(rv_mask, pixel_spacing),
        sigma=float(sigma),
        mode="nearest",
    )
    allowed_coords = np.argwhere(local_roi)
    if allowed_coords.size == 0:
        return np.zeros_like(rv_mask, dtype=bool), 0
    allowed_values = smooth_distance[local_roi]
    order = np.argsort(allowed_values, kind="mergesort")
    target_count = int(np.clip(target_count, 1, allowed_coords.shape[0]))
    raw_count = target_count
    best = None
    best_error = np.inf
    visited = set()

    for _ in range(12):
        raw_count = int(np.clip(raw_count, 1, allowed_coords.shape[0]))
        if raw_count in visited:
            break
        visited.add(raw_count)
        candidate = np.zeros_like(rv_mask, dtype=bool)
        keep = allowed_coords[order[:raw_count]]
        candidate[keep[:, 0], keep[:, 1]] = True
        candidate = connect_rv_fragments(
            candidate,
            original_rv=original_rv,
            allowed_mask=allowed_mask,
            neighbor_reference=neighbor_reference,
            closing_radius=0,
            max_connection_distance=max_connection_distance,
            corridor_radius=corridor_radius,
            min_fragment_area=min_fragment_area,
        )
        candidate = repair_rv_topology(
            candidate,
            original_rv=original_rv,
            allowed_mask=allowed_mask,
            neighbor_reference=neighbor_reference,
        )
        candidate_metrics = {
            "rv_betti0": betti(candidate)[0],
            "rv_betti1": betti(candidate)[1],
        }
        if rv_topology_ok(candidate_metrics):
            error = abs(int(candidate.sum()) - int(target_count))
            if error < best_error:
                best = candidate
                best_error = error
        area_error = int(target_count) - int(candidate.sum())
        if area_error == 0:
            break
        raw_count += area_error

    if best is None:
        return rv_mask.copy(), int(rv_mask.sum())
    return best, int(best.sum())


def propagate_previous_rv(
        previous_label_slice,
        current_anchor,
        allowed_mask,
        max_scale_step=0.15):
    """Propagate corrected RV from t-1 using the Myo/LV affine anchor."""
    if previous_label_slice is None:
        return None, {
            "available": False,
            "shift": 0.0,
            "scale": 1.0,
        }
    previous_label_slice = np.asarray(previous_label_slice)
    previous_rv = previous_label_slice == RV_LABEL
    previous_anchor = np.logical_or(
        previous_label_slice == MYO_LABEL,
        previous_label_slice == LV_LABEL,
    )
    current_anchor = np.asarray(current_anchor, dtype=bool)
    if not np.any(previous_rv):
        return None, {
            "available": False,
            "shift": 0.0,
            "scale": 1.0,
        }

    previous_center = centroid(previous_anchor)
    current_center = centroid(current_anchor)
    if (
            not np.all(np.isfinite(previous_center))
            or not np.all(np.isfinite(current_center))):
        previous_center = centroid(previous_rv)
        current_center = previous_center.copy()

    scale = 1.0
    if np.any(previous_anchor) and np.any(current_anchor):
        scale = np.sqrt(
            float(current_anchor.sum()) / float(previous_anchor.sum())
        )
        scale = float(np.clip(
            scale,
            1.0 - float(max_scale_step),
            1.0 + float(max_scale_step),
        ))
    inverse_scale = 1.0 / scale
    matrix = np.eye(2, dtype=np.float64) * inverse_scale
    offset = previous_center - current_center * inverse_scale
    propagated = ndimage.affine_transform(
        previous_rv.astype(np.uint8),
        matrix=matrix,
        offset=offset,
        output_shape=previous_rv.shape,
        order=0,
        mode="constant",
        cval=0,
        prefilter=False,
    ).astype(bool)
    propagated = repair_rv_topology(
        np.logical_and(propagated, allowed_mask),
        original_rv=propagated,
        allowed_mask=allowed_mask,
    )
    return propagated, {
        "available": bool(np.any(propagated)),
        "shift": float(np.linalg.norm(current_center - previous_center)),
        "scale": scale,
    }


def normalize_deformation_field(field, spatial_shape):
    """Return a NODEO displacement field as [X,Y,Z,3]."""
    field = np.asarray(field, dtype=np.float64)
    field = np.squeeze(field)
    expected = tuple(int(value) for value in spatial_shape) + (3,)
    if field.shape == expected:
        return field
    channel_first = (3,) + tuple(int(value) for value in spatial_shape)
    if field.shape == channel_first:
        return np.moveaxis(field, 0, -1)
    raise ValueError(
        "Expected deformation field shape %s or %s, got %s"
        % (expected, channel_first, field.shape)
    )


def propagate_rv_between_nodeo_fields(
        previous_rv,
        previous_field,
        current_field,
        iterations=12):
    """Warp corrected RV t-1 to t through NODEO's source-coordinate maps."""
    previous_rv = np.asarray(previous_rv, dtype=bool)
    spatial_shape = previous_rv.shape
    previous_field = normalize_deformation_field(
        previous_field,
        spatial_shape,
    )
    current_field = normalize_deformation_field(
        current_field,
        spatial_shape,
    )
    grid = np.indices(spatial_shape, dtype=np.float64)
    source_coords = grid + np.moveaxis(current_field, -1, 0)
    relative_coords = grid + np.moveaxis(
        current_field - previous_field,
        -1,
        0,
    )
    bounds = np.asarray(spatial_shape, dtype=np.float64) - 1.0
    for _ in range(int(iterations)):
        sampled_previous = np.stack([
            ndimage.map_coordinates(
                previous_field[..., axis],
                relative_coords,
                order=1,
                mode="nearest",
                prefilter=False,
            )
            for axis in range(3)
        ])
        relative_coords = source_coords - sampled_previous
        for axis in range(3):
            relative_coords[axis] = np.clip(
                relative_coords[axis],
                0.0,
                bounds[axis],
            )
    return ndimage.map_coordinates(
        previous_rv.astype(np.uint8),
        relative_coords,
        order=0,
        mode="constant",
        cval=0,
        prefilter=False,
    ).astype(bool)


def blend_rv_with_temporal_reference(
        clipped_rv,
        temporal_reference,
        allowed_mask,
        temporal_weight,
        corridor_radius,
        sdf_sigma,
        pixel_spacing,
        max_area_change_ratio):
    """Fuse current raw RV with the propagated, corrected RV from t-1."""
    temporal = repair_rv_topology(
        np.logical_and(temporal_reference, allowed_mask),
        original_rv=temporal_reference,
        allowed_mask=allowed_mask,
    )
    if not np.any(temporal):
        return None, 0

    raw_support = ndimage.binary_dilation(
        temporal,
        structure=disk(max(1, int(corridor_radius) + 1)),
    )
    supported_raw = np.logical_and(clipped_rv, raw_support)
    raw_for_blend = supported_raw if np.any(supported_raw) else temporal
    temporal_weight = float(np.clip(temporal_weight, 0.0, 1.0))
    blended_distance = (
        temporal_weight * signed_distance(temporal, pixel_spacing)
        + (1.0 - temporal_weight)
        * signed_distance(raw_for_blend, pixel_spacing)
    )
    if sdf_sigma > 0:
        blended_distance = ndimage.gaussian_filter(
            blended_distance,
            sigma=float(sdf_sigma),
            mode="nearest",
        )

    temporal_count = int(temporal.sum())
    raw_count = int(supported_raw.sum()) if np.any(supported_raw) else temporal_count
    blended_target = int(round(
        temporal_weight * temporal_count
        + (1.0 - temporal_weight) * raw_count
    ))
    minimum_count = int(round(
        temporal_count * (1.0 - float(max_area_change_ratio))
    ))
    maximum_count = int(round(
        temporal_count * (1.0 + float(max_area_change_ratio))
    ))
    target_count = int(np.clip(
        blended_target,
        max(1, minimum_count),
        max(1, maximum_count),
    ))

    local_roi = np.logical_and(
        ndimage.binary_dilation(
            np.logical_or(temporal, supported_raw),
            structure=disk(max(2, int(corridor_radius) + 2)),
        ),
        allowed_mask,
    )
    coords = np.argwhere(local_roi)
    if coords.size == 0:
        return temporal, temporal_count
    values = blended_distance[local_roi]
    order = np.argsort(values, kind="mergesort")
    keep_count = min(target_count, coords.shape[0])
    candidate = np.zeros_like(temporal, dtype=bool)
    keep = coords[order[:keep_count]]
    candidate[keep[:, 0], keep[:, 1]] = True
    candidate = repair_rv_topology(
        candidate,
        original_rv=np.logical_or(temporal, supported_raw),
        allowed_mask=allowed_mask,
        neighbor_reference=temporal,
    )
    return candidate, target_count


def correct_rv(
        original_rv,
        protected_mask,
        neighbor_reference=None,
        temporal_reference=None,
        temporal_weight=0.85,
        temporal_max_area_change=0.15,
        closing_radius=1,
        max_connection_distance=3,
        corridor_radius=2,
        min_fragment_area=2,
        small_area_threshold=30,
        sdf_sigma=0.5,
        pixel_spacing=(1.0, 1.0),
        min_iou=0.70,
        max_centroid_shift=2.5,
        max_area_error_ratio=0.20):
    """Repair RV using current raw evidence and propagated corrected t-1 RV."""
    original_rv = np.asarray(original_rv, dtype=bool)
    protected_mask = np.asarray(protected_mask, dtype=bool)
    allowed_mask = ~protected_mask
    clipped_rv = np.logical_and(original_rv, allowed_mask)
    if neighbor_reference is not None:
        neighbor_reference = np.logical_and(
            np.asarray(neighbor_reference, dtype=bool),
            allowed_mask,
        )
    if temporal_reference is not None:
        temporal_reference = np.logical_and(
            np.asarray(temporal_reference, dtype=bool),
            allowed_mask,
        )
    target_count = int(clipped_rv.sum())
    if temporal_reference is not None and np.any(temporal_reference):
        temporal_candidate, temporal_target = blend_rv_with_temporal_reference(
            clipped_rv,
            temporal_reference=temporal_reference,
            allowed_mask=allowed_mask,
            temporal_weight=temporal_weight,
            corridor_radius=corridor_radius,
            sdf_sigma=sdf_sigma,
            pixel_spacing=pixel_spacing,
            max_area_change_ratio=temporal_max_area_change,
        )
        if temporal_candidate is not None and betti(temporal_candidate) == (1, 0):
            temporal_iou = mask_iou(
                temporal_candidate,
                temporal_reference,
            )
            temporal_shift = mask_centroid_shift(
                temporal_candidate,
                temporal_reference,
            )
            if temporal_iou >= 0.60 and temporal_shift <= 3.0:
                raw_iou = mask_iou(temporal_candidate, clipped_rv)
                return temporal_candidate, {
                    "accepted": True,
                    "corrected": True,
                    "status": "temporal_propagation",
                    "target_count": temporal_target,
                    "smoothed_count": int(temporal_candidate.sum()),
                    "iou": raw_iou,
                    "centroid_shift": (
                        mask_centroid_shift(temporal_candidate, clipped_rv)
                        if np.any(clipped_rv)
                        else 0.0
                    ),
                    "area_error_ratio": (
                        abs(int(temporal_candidate.sum()) - temporal_target)
                        / float(max(1, temporal_target))
                    ),
                    "temporal_iou": temporal_iou,
                }
        temporal_fallback = repair_rv_topology(
            temporal_reference,
            original_rv=temporal_reference,
            allowed_mask=allowed_mask,
        )
        if betti(temporal_fallback) == (1, 0):
            return temporal_fallback, {
                "accepted": True,
                "corrected": True,
                "status": "temporal_fallback",
                "target_count": int(temporal_fallback.sum()),
                "smoothed_count": int(temporal_fallback.sum()),
                "iou": mask_iou(temporal_fallback, clipped_rv),
                "centroid_shift": (
                    mask_centroid_shift(temporal_fallback, clipped_rv)
                    if np.any(clipped_rv)
                    else 0.0
                ),
                "area_error_ratio": 0.0,
                "temporal_iou": 1.0,
            }

    if target_count == 0:
        return np.zeros_like(original_rv, dtype=bool), {
            "accepted": True,
            "corrected": False,
            "status": "missing_rv",
            "target_count": 0,
            "iou": 1.0,
            "centroid_shift": 0.0,
            "area_error_ratio": 0.0,
            "temporal_iou": 0.0,
        }

    if betti(clipped_rv) == (1, 0):
        return clipped_rv, {
            "accepted": True,
            "corrected": False,
            "status": "already_valid",
            "target_count": target_count,
            "smoothed_count": target_count,
            "iou": 1.0,
            "centroid_shift": 0.0,
            "area_error_ratio": 0.0,
            "temporal_iou": 0.0,
        }

    primary = select_rv_primary_component(
        clipped_rv,
        original_rv=original_rv,
        neighbor_reference=neighbor_reference,
    )
    if closing_radius > 0:
        primary_corridor = np.logical_and(
            ndimage.binary_dilation(
                clipped_rv,
                structure=disk(max(1, int(corridor_radius))),
            ),
            allowed_mask,
        )
        primary = np.logical_and(
            ndimage.binary_closing(
                primary,
                structure=disk(closing_radius),
            ),
            primary_corridor,
        )
    primary_repaired = repair_rv_topology(
        primary,
        original_rv=original_rv,
        allowed_mask=allowed_mask,
        neighbor_reference=neighbor_reference,
    )

    if target_count < int(small_area_threshold):
        candidate = primary_repaired
        candidate_valid = betti(candidate) == (1, 0)
        return candidate if candidate_valid else clipped_rv, {
            "accepted": bool(candidate_valid),
            "corrected": bool(candidate_valid),
            "status": (
                "small_rv_primary_component"
                if candidate_valid
                else "rejected_small_rv"
            ),
            "target_count": target_count,
            "smoothed_count": int(
                candidate.sum() if candidate_valid else clipped_rv.sum()
            ),
            "iou": mask_iou(
                candidate if candidate_valid else clipped_rv,
                clipped_rv,
            ),
            "centroid_shift": mask_centroid_shift(
                candidate if candidate_valid else clipped_rv,
                clipped_rv,
            ),
            "area_error_ratio": abs(
                int(candidate.sum() if candidate_valid else clipped_rv.sum())
                - target_count
            ) / float(target_count),
            "temporal_iou": 0.0,
        }

    connected = connect_rv_fragments(
        clipped_rv,
        original_rv=original_rv,
        allowed_mask=allowed_mask,
        neighbor_reference=neighbor_reference,
        closing_radius=closing_radius,
        max_connection_distance=max_connection_distance,
        corridor_radius=corridor_radius,
        min_fragment_area=min_fragment_area,
    )
    repaired = repair_rv_topology(
        connected,
        original_rv=original_rv,
        allowed_mask=allowed_mask,
        neighbor_reference=neighbor_reference,
    )
    conservative_candidates = [
        candidate
        for candidate in (primary_repaired, repaired)
        if betti(candidate) == (1, 0)
    ]
    base = max(
        conservative_candidates,
        key=lambda candidate: mask_iou(candidate, clipped_rv),
        default=clipped_rv,
    )

    smoothed, smoothed_count = smooth_rv_signed_distance(
        base,
        original_rv=original_rv,
        allowed_mask=allowed_mask,
        neighbor_reference=neighbor_reference,
        target_count=target_count,
        sigma=sdf_sigma,
        pixel_spacing=pixel_spacing,
        max_connection_distance=max_connection_distance,
        corridor_radius=corridor_radius,
        min_fragment_area=min_fragment_area,
    )
    smoothed_iou = mask_iou(smoothed, clipped_rv)
    smoothed_shift = mask_centroid_shift(smoothed, clipped_rv)
    smoothed_area_error = (
        abs(int(smoothed.sum()) - target_count) / float(target_count)
    )
    smoothed_accepted = (
        betti(smoothed) == (1, 0)
        and smoothed_iou >= float(min_iou)
        and smoothed_shift <= float(max_centroid_shift)
        and smoothed_area_error <= float(max_area_error_ratio)
    )
    if smoothed_accepted:
        return smoothed, {
            "accepted": True,
            "corrected": True,
            "status": "signed_distance_smoothed",
            "target_count": target_count,
            "smoothed_count": smoothed_count,
            "iou": smoothed_iou,
            "centroid_shift": smoothed_shift,
            "area_error_ratio": smoothed_area_error,
            "temporal_iou": 0.0,
        }

    if betti(base) == (1, 0):
        return base, {
            "accepted": True,
            "corrected": True,
            "status": "conservative_topology_fallback",
            "target_count": target_count,
            "smoothed_count": int(base.sum()),
            "iou": mask_iou(base, clipped_rv),
            "centroid_shift": mask_centroid_shift(base, clipped_rv),
            "area_error_ratio": (
                abs(int(base.sum()) - target_count) / float(target_count)
            ),
            "temporal_iou": 0.0,
        }
    return clipped_rv, {
        "accepted": False,
        "corrected": False,
        "status": "rejected_invalid_topology",
        "target_count": target_count,
        "smoothed_count": int(clipped_rv.sum()),
        "iou": 1.0,
        "centroid_shift": 0.0,
        "area_error_ratio": 0.0,
        "temporal_iou": 0.0,
    }


def validate_sector_config(n_sectors, window_size):
    n_sectors = int(n_sectors)
    window_size = int(window_size)
    if n_sectors < 3:
        raise ValueError("n_sectors must be at least 3, got %d" % n_sectors)
    if window_size < 1 or window_size > n_sectors:
        raise ValueError(
            "window_size must be in [1, n_sectors], got %d for %d sectors"
            % (window_size, n_sectors)
        )
    return n_sectors, window_size


def circular_sector_maps(shape, center, n_sectors, pixel_spacing=(1.0, 1.0)):
    """Return angular sector ids and physical radius for every pixel center."""
    spacing_axis0, spacing_axis1 = (
        float(pixel_spacing[0]),
        float(pixel_spacing[1]),
    )
    yy, xx = np.indices(shape)
    dy = (yy.astype(np.float64) - center[0]) * spacing_axis0
    dx = (xx.astype(np.float64) - center[1]) * spacing_axis1
    radius = np.hypot(dx, dy)
    theta = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)
    sectors = np.floor(theta * int(n_sectors) / (2.0 * np.pi)).astype(np.int32)
    sectors = np.clip(sectors, 0, int(n_sectors) - 1)
    return sectors, radius


def integrate_sector_areas(mask, sectors, n_sectors, pixel_area):
    """Integrate A_k = integral_{sector k} 1_myo(x,y) dA by pixel quadrature."""
    weights = np.asarray(mask, dtype=np.float64).reshape(-1) * float(pixel_area)
    return np.bincount(
        np.asarray(sectors).reshape(-1),
        weights=weights,
        minlength=int(n_sectors),
    ).astype(np.float64)


def sliding_window_interpolate(values, window_size):
    """Interpolate every circular sector from the same N-sector moving window.

    This is deliberately unconditional: it has no z-score, threshold, median
    outlier mask, or topology gate. Circular wrapping joins the final sector to
    sector zero. A uniform kernel also preserves the total integrated area.
    """
    values = np.asarray(values, dtype=np.float64)
    _, window_size = validate_sector_config(values.size, window_size)
    if window_size == 1:
        return np.maximum(values.copy(), 0.0)
    interpolated = ndimage.uniform_filter1d(
        values,
        size=window_size,
        mode="wrap",
        origin=0,
    )
    return np.maximum(interpolated, 0.0)


def area_targets_to_counts(target_areas, pixel_area):
    """Convert physical areas to integer pixels while preserving rounded total area."""
    raw_counts = np.maximum(
        np.asarray(target_areas, dtype=np.float64) / float(pixel_area),
        0.0,
    )
    counts = np.floor(raw_counts).astype(np.int32)
    count_total = int(np.rint(raw_counts.sum()))
    missing = count_total - int(counts.sum())
    if missing > 0:
        fractions = raw_counts - counts
        order = np.argsort(-fractions, kind="mergesort")
        counts[order[:missing]] += 1
    return counts


def circular_fill_missing(values):
    """Linearly fill missing values on a periodic one-dimensional profile."""
    values = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(values)
    if not np.any(valid):
        return np.zeros_like(values)
    if np.all(valid):
        return values.copy()
    indices = np.arange(values.size, dtype=np.float64)
    valid_indices = indices[valid]
    valid_values = values[valid]
    periodic_indices = np.concatenate([
        valid_indices - values.size,
        valid_indices,
        valid_indices + values.size,
    ])
    periodic_values = np.tile(valid_values, 3)
    return np.interp(indices, periodic_indices, periodic_values)


def myocardium_radial_anchors(myo_mask, sectors, radius, n_sectors):
    """Measure the median Myo radius in every sector using Myo alone."""
    anchors = np.full(int(n_sectors), np.nan, dtype=np.float64)
    for sector_id in range(int(n_sectors)):
        sector_myo = np.logical_and(myo_mask, sectors == sector_id)
        if np.any(sector_myo):
            anchors[sector_id] = float(np.median(radius[sector_myo]))
    return circular_fill_missing(anchors)


def enforce_single_myo_ring(myo_mask, center):
    """Keep one Myo component and exactly one central cavity, using Myo only."""
    myo_mask = np.asarray(myo_mask, dtype=bool)
    if not np.any(myo_mask):
        return myo_mask.copy()

    connected = myo_mask.copy()
    if betti(connected)[0] > 1:
        for closing_radius in (1, 2):
            candidate = ndimage.binary_closing(
                connected,
                structure=disk(closing_radius),
            )
            connected = candidate
            if betti(connected)[0] == 1:
                break
    connected = main_component(connected, reference=myo_mask)

    filled = ndimage.binary_fill_holes(connected, structure=BG4)
    holes = np.logical_and(filled, ~connected)
    hole_labels, hole_count = ndimage.label(holes, structure=BG4)
    if hole_count == 0:
        return connected

    center_index = np.rint(center).astype(np.int32)
    center_index[0] = np.clip(center_index[0], 0, connected.shape[0] - 1)
    center_index[1] = np.clip(center_index[1], 0, connected.shape[1] - 1)
    central_hole_id = int(hole_labels[tuple(center_index)])
    if central_hole_id == 0:
        sizes = ndimage.sum(
            holes,
            labels=hole_labels,
            index=np.arange(1, hole_count + 1),
        )
        central_hole_id = int(np.argmax(sizes)) + 1

    single_ring = filled.copy()
    single_ring[hole_labels == central_hole_id] = False
    return single_ring


def radial_extent_profile(mask, sectors, radius, n_sectors):
    """Return the maximum physical radius reached by a mask in each sector."""
    profile = np.full(int(n_sectors), np.nan, dtype=np.float64)
    for sector_id in range(int(n_sectors)):
        sector_mask = np.logical_and(mask, sectors == sector_id)
        if np.any(sector_mask):
            profile[sector_id] = float(np.max(radius[sector_mask]))
    return circular_fill_missing(profile)


def central_cavity_mask(myo_mask, center):
    """Return the Myo hole containing its center, or the largest enclosed hole."""
    myo_mask = np.asarray(myo_mask, dtype=bool)
    filled = ndimage.binary_fill_holes(myo_mask, structure=BG4)
    holes = np.logical_and(filled, ~myo_mask)
    hole_labels, hole_count = ndimage.label(holes, structure=BG4)
    if hole_count == 0:
        return np.zeros_like(myo_mask, dtype=bool)

    center_index = np.rint(center).astype(np.int32)
    center_index[0] = np.clip(center_index[0], 0, myo_mask.shape[0] - 1)
    center_index[1] = np.clip(center_index[1], 0, myo_mask.shape[1] - 1)
    cavity_id = int(hole_labels[tuple(center_index)])
    if cavity_id == 0:
        sizes = ndimage.sum(
            holes,
            labels=hole_labels,
            index=np.arange(1, hole_count + 1),
        )
        cavity_id = int(np.argmax(sizes)) + 1
    return hole_labels == cavity_id


def smooth_myo_contours(
        myo_mask,
        center,
        n_sectors,
        contour_window,
        pixel_spacing):
    """Smooth both radial Myo contours and return (Myo ring, filled LV cavity)."""
    n_sectors, contour_window = validate_sector_config(
        n_sectors,
        contour_window,
    )
    sectors, radius = circular_sector_maps(
        myo_mask.shape,
        center,
        n_sectors,
        pixel_spacing=pixel_spacing,
    )
    epicardium = ndimage.binary_fill_holes(myo_mask, structure=BG4)
    outer_radius = radial_extent_profile(
        epicardium,
        sectors,
        radius,
        n_sectors,
    )
    outer_radius = sliding_window_interpolate(
        outer_radius,
        contour_window,
    )
    smoothed_epicardium = radius <= outer_radius[sectors]

    cavity = central_cavity_mask(myo_mask, center)
    if not np.any(cavity):
        return smoothed_epicardium, np.zeros_like(myo_mask, dtype=bool)

    inner_radius = radial_extent_profile(
        cavity,
        sectors,
        radius,
        n_sectors,
    )
    inner_radius = sliding_window_interpolate(
        inner_radius,
        contour_window,
    )
    min_wall = min(float(pixel_spacing[0]), float(pixel_spacing[1]))
    inner_radius = np.minimum(
        inner_radius,
        np.maximum(outer_radius - min_wall, 0.0),
    )
    filled_lv = radius <= inner_radius[sectors]
    smoothed_myo = np.logical_and(smoothed_epicardium, ~filled_lv)
    return smoothed_myo, filled_lv


def gaussian_smooth_filled_mask(mask, sigma, reference=None):
    """Smooth one binary contour in signed-distance space and fill its holes."""
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return np.zeros_like(mask, dtype=bool)
    sigma = float(sigma)
    if sigma < 0:
        raise ValueError("Gaussian contour sigma must be non-negative.")
    base = main_component(mask, reference=reference)
    if sigma > 0:
        signed_distance = (
            ndimage.distance_transform_edt(base)
            - ndimage.distance_transform_edt(~base)
        )
        base = ndimage.gaussian_filter(
            signed_distance, sigma=sigma, mode="nearest"
        ) >= 0.0
        base = main_component(base, reference=mask)
    return ndimage.binary_fill_holes(base, structure=BG4).astype(bool)


def gaussian_anatomy_contour_slice(label_slice, sigma=0.8):
    """Smooth MYO/RV contours; derive LV solely from the MYO inner cavity."""
    label_slice = np.asarray(label_slice, dtype=np.int16)
    before = topology_metrics(label_slice)
    original_myo = label_slice == MYO_LABEL
    original_rv = label_slice == RV_LABEL

    myo_corr = np.zeros_like(original_myo, dtype=bool)
    filled_lv = np.zeros_like(original_myo, dtype=bool)
    status = "missing_myo"
    if np.any(original_myo):
        center = centroid(original_myo)
        outer_seed = ndimage.binary_fill_holes(
            main_component(original_myo), structure=BG4
        )
        outer = gaussian_smooth_filled_mask(
            outer_seed, sigma=sigma, reference=outer_seed
        )
        cavity_seed = central_cavity_mask(original_myo, center)
        if np.any(cavity_seed):
            filled_lv = gaussian_smooth_filled_mask(
                cavity_seed, sigma=sigma, reference=cavity_seed
            )
            filled_lv = np.logical_and(filled_lv, outer)
        myo_corr = np.logical_and(outer, ~filled_lv)
        status = "gaussian_contours_myo_lv_filled"

    protected = np.logical_or(myo_corr, filled_lv)
    rv_corr = gaussian_smooth_filled_mask(
        original_rv, sigma=sigma, reference=original_rv
    )
    rv_corr = np.logical_and(rv_corr, ~protected)
    corrected = redraw_slice_with_myo_priority(
        label_slice, rv_corr, myo_corr, filled_lv
    )
    after = topology_metrics(corrected)
    target_count = int(original_rv.sum())
    rv_summary = {
        "corrected": bool(np.any(original_rv)),
        "status": "gaussian_contour_smoothed_and_filled",
        "target_count": target_count,
        "iou": mask_iou(rv_corr, original_rv),
        "centroid_shift": (
            mask_centroid_shift(rv_corr, original_rv)
            if np.any(rv_corr) and np.any(original_rv) else 0.0
        ),
        "area_error_ratio": (
            abs(int(rv_corr.sum()) - target_count) / float(target_count)
            if target_count > 0 else 0.0
        ),
        "temporal_iou": 0.0,
        "temporal_reference_available": 0,
        "temporal_reference_shift": 0.0,
        "temporal_reference_scale": 1.0,
        "temporal_reference_method": "disabled_gaussian_contours",
    }
    return corrected, before, after, True, status, None, rv_summary


def reconstruct_myo_from_sector_areas(
        shape,
        original_myo,
        center,
        target_areas,
        pixel_spacing,
        pixel_area):
    """Reconstruct Myo independently from RV/LV using its radial sector bands."""
    n_sectors = int(np.asarray(target_areas).size)
    sectors, radius = circular_sector_maps(
        shape,
        center,
        n_sectors,
        pixel_spacing=pixel_spacing,
    )
    radial_anchors = myocardium_radial_anchors(
        np.asarray(original_myo, dtype=bool),
        sectors,
        radius,
        n_sectors,
    )
    target_counts = area_targets_to_counts(target_areas, pixel_area)

    myocardium = np.zeros(shape, dtype=bool)
    for sector_id, target_count in enumerate(target_counts):
        if target_count <= 0:
            continue
        sector_candidate = sectors == sector_id
        coords = np.argwhere(sector_candidate)
        if coords.size == 0:
            continue
        sector_radius = radius[sector_candidate]
        radial_distance = np.abs(
            sector_radius - radial_anchors[sector_id]
        )
        # Select an annular band around Myo's own median radius. RV and LV are
        # deliberately absent from both the candidate set and the ranking.
        order = np.lexsort((sector_radius, radial_distance))
        keep = coords[order[:min(int(target_count), coords.shape[0])]]
        myocardium[keep[:, 0], keep[:, 1]] = True

    return enforce_single_myo_ring(myocardium, center)


def redraw_slice_with_myo_priority(original, rv_corr, myo_corr, filled_lv):
    """Attach RV, fill LV cavity, and make Myo win all intersections."""
    out = np.zeros(original.shape, dtype=np.int16)
    out[rv_corr] = RV_LABEL
    out[filled_lv] = LV_LABEL
    # This assignment must remain last: MYO has explicit overlap priority.
    out[myo_corr] = MYO_LABEL
    return out


def correct_slice(
        label_slice,
        n_sectors,
        window_size,
        contour_window,
        pixel_spacing,
        previous_corrected_slice,
        propagated_rv_reference,
        rv_neighbor_reference,
        rv_temporal_weight,
        rv_temporal_max_area_change,
        rv_temporal_max_scale_step,
        rv_closing_radius,
        rv_max_connection_distance,
        rv_corridor_radius,
        rv_min_fragment_area,
        rv_small_area_threshold,
        rv_sdf_sigma):
    """Correct one slice; topology is measured but never used as a gate."""
    n_sectors, window_size = validate_sector_config(n_sectors, window_size)
    pixel_spacing = tuple(float(v) for v in pixel_spacing)
    pixel_area = float(pixel_spacing[0] * pixel_spacing[1])
    before = topology_metrics(label_slice)

    original_myo = label_slice == MYO_LABEL
    original_lv = label_slice == LV_LABEL
    sectors = None
    sector_summary = None
    did_correct = False
    myo_status = "missing_myo"

    if np.any(original_myo):
        center = centroid(original_myo)
        if np.all(np.isfinite(center)):
            sectors, _ = circular_sector_maps(
                label_slice.shape,
                center,
                n_sectors,
                pixel_spacing=pixel_spacing,
            )
            areas_before = integrate_sector_areas(
                original_myo,
                sectors,
                n_sectors,
                pixel_area=pixel_area,
            )
            target_areas = sliding_window_interpolate(
                areas_before,
                window_size,
            )
            myo_corr = reconstruct_myo_from_sector_areas(
                label_slice.shape,
                original_myo,
                center,
                target_areas,
                pixel_spacing=pixel_spacing,
                pixel_area=pixel_area,
            )
            myo_corr, filled_lv = smooth_myo_contours(
                myo_corr,
                center,
                n_sectors=n_sectors,
                contour_window=contour_window,
                pixel_spacing=pixel_spacing,
            )
            did_correct = True
            myo_status = "corrected"
            sector_summary = {
                "areas_before": areas_before,
                "areas_target": target_areas,
            }
        else:
            myo_corr = original_myo.copy()
            filled_lv = original_lv.copy()
            myo_status = "invalid_myo_center"
    else:
        myo_corr = np.zeros_like(original_myo, dtype=bool)
        filled_lv = original_lv.copy()

    protected_mask = np.logical_or(myo_corr, filled_lv)
    if propagated_rv_reference is not None:
        temporal_reference = np.logical_and(
            propagated_rv_reference,
            ~protected_mask,
        )
        temporal_summary = {
            "available": bool(np.any(temporal_reference)),
            "shift": 0.0,
            "scale": 1.0,
            "method": "nodeo_deformation",
        }
    else:
        temporal_reference, temporal_summary = propagate_previous_rv(
            previous_corrected_slice,
            current_anchor=protected_mask,
            allowed_mask=~protected_mask,
            max_scale_step=rv_temporal_max_scale_step,
        )
        temporal_summary["method"] = (
            "anchor_affine"
            if temporal_summary["available"]
            else "none"
        )
    rv_corr, rv_summary = correct_rv(
        label_slice == RV_LABEL,
        protected_mask=protected_mask,
        neighbor_reference=rv_neighbor_reference,
        temporal_reference=temporal_reference,
        temporal_weight=rv_temporal_weight,
        temporal_max_area_change=rv_temporal_max_area_change,
        closing_radius=rv_closing_radius,
        max_connection_distance=rv_max_connection_distance,
        corridor_radius=rv_corridor_radius,
        min_fragment_area=rv_min_fragment_area,
        small_area_threshold=rv_small_area_threshold,
        sdf_sigma=rv_sdf_sigma,
        pixel_spacing=pixel_spacing,
        min_iou=0.70,
        max_centroid_shift=2.5,
        max_area_error_ratio=0.20,
    )
    rv_summary["temporal_reference_available"] = int(
        temporal_summary["available"]
    )
    rv_summary["temporal_reference_shift"] = float(
        temporal_summary["shift"]
    )
    rv_summary["temporal_reference_scale"] = float(
        temporal_summary["scale"]
    )
    rv_summary["temporal_reference_method"] = temporal_summary["method"]
    corrected = redraw_slice_with_myo_priority(
        label_slice,
        rv_corr,
        myo_corr,
        filled_lv,
    )
    after = topology_metrics(corrected)
    if sector_summary is not None:
        sector_summary["areas_after"] = integrate_sector_areas(
            corrected == MYO_LABEL,
            sectors,
            n_sectors,
            pixel_area=pixel_area,
        )
    return (
        corrected,
        before,
        after,
        did_correct,
        myo_status,
        sector_summary,
        rv_summary,
    )


def neighboring_rv_reference(sequence, time_index, slice_index):
    """Pick a same-frame adjacent-slice RV reference for initialization."""
    current = sequence[time_index, :, :, slice_index] == RV_LABEL
    candidates = []
    for neighbor_time, neighbor_slice in (
            (time_index, slice_index - 1),
            (time_index, slice_index + 1)):
        if (
                0 <= neighbor_time < sequence.shape[0]
                and 0 <= neighbor_slice < sequence.shape[3]):
            candidate = (
                sequence[neighbor_time, :, :, neighbor_slice] == RV_LABEL
            )
            if np.any(candidate):
                candidates.append(candidate)
    if not candidates:
        return None

    current_support = ndimage.binary_dilation(current, structure=disk(3))
    current_center = centroid(current)

    def reference_score(candidate):
        overlap = int(np.logical_and(candidate, current_support).sum())
        if np.all(np.isfinite(current_center)):
            center_distance = mask_centroid_shift(candidate, current)
        else:
            center_distance = 0.0
        area_difference = abs(int(candidate.sum()) - int(current.sum()))
        return overlap, -center_distance, -area_difference

    return max(candidates, key=reference_score).copy()


def correct_label_sequence(
        labels,
        n_sectors=72,
        window_size=7,
        contour_window=None,
        rv_closing_radius=1,
        rv_max_connection_distance=3,
        rv_corridor_radius=2,
        rv_min_fragment_area=2,
        rv_small_area_threshold=30,
        rv_sdf_sigma=0.5,
        rv_temporal_weight=0.85,
        rv_temporal_max_area_change=0.15,
        rv_temporal_max_scale_step=0.15,
        rv_deformation_fields=None,
        pixel_spacing=(1.0, 1.0),
        allowed_slices=None,
        postprocess_mode="sector",
        anatomy_gaussian_sigma=0.8,
        enforce_rv_myo_attachment=True,
        rv_myo_max_gap=0,
        rv_myo_min_contact_pixels=8):
    """Apply the workflow to [T,X,Y,Z] or [X,Y,Z] labels."""
    n_sectors, window_size = validate_sector_config(n_sectors, window_size)
    if contour_window is None:
        contour_window = window_size
    _, contour_window = validate_sector_config(n_sectors, contour_window)
    if int(rv_closing_radius) < 0:
        raise ValueError("rv_closing_radius must be non-negative")
    if int(rv_max_connection_distance) < 1:
        raise ValueError("rv_max_connection_distance must be at least 1")
    if int(rv_corridor_radius) < 1:
        raise ValueError("rv_corridor_radius must be at least 1")
    if int(rv_min_fragment_area) < 1:
        raise ValueError("rv_min_fragment_area must be at least 1")
    if int(rv_small_area_threshold) < 1:
        raise ValueError("rv_small_area_threshold must be at least 1")
    if float(rv_sdf_sigma) < 0:
        raise ValueError("rv_sdf_sigma must be non-negative")
    if postprocess_mode not in ("sector", "gaussian_contours"):
        raise ValueError(
            "postprocess_mode must be 'sector' or 'gaussian_contours'."
        )
    if float(anatomy_gaussian_sigma) < 0:
        raise ValueError("anatomy_gaussian_sigma must be non-negative")
    if int(rv_myo_max_gap) < 0:
        raise ValueError("rv_myo_max_gap must be non-negative")
    if int(rv_myo_min_contact_pixels) < 1:
        raise ValueError("rv_myo_min_contact_pixels must be at least 1")
    if not 0.0 <= float(rv_temporal_weight) <= 1.0:
        raise ValueError("rv_temporal_weight must be in [0, 1]")
    if not 0.0 <= float(rv_temporal_max_area_change) < 1.0:
        raise ValueError("rv_temporal_max_area_change must be in [0, 1)")
    if not 0.0 <= float(rv_temporal_max_scale_step) < 1.0:
        raise ValueError("rv_temporal_max_scale_step must be in [0, 1)")
    labels = np.asarray(labels, dtype=np.int16)
    input_was_3d = labels.ndim == 3
    sequence = labels[np.newaxis] if input_was_3d else labels
    if sequence.ndim != 4:
        raise ValueError(
            "Expected labels with shape [T,X,Y,Z] or [X,Y,Z], got %s"
            % (labels.shape,)
        )

    pixel_spacing = tuple(float(v) for v in pixel_spacing)
    if len(pixel_spacing) != 2 or min(pixel_spacing) <= 0:
        raise ValueError("pixel_spacing must contain two positive values")
    pixel_area = float(pixel_spacing[0] * pixel_spacing[1])
    corrected = sequence.copy()
    if allowed_slices is not None:
        allowed_slices = np.asarray(allowed_slices, dtype=bool).reshape(-1)
        if allowed_slices.size != sequence.shape[3]:
            raise ValueError(
                "allowed_slices has length %d, expected %d."
                % (allowed_slices.size, sequence.shape[3])
            )
        sequence = restrict_labels_to_slices(sequence, allowed_slices)
        corrected = sequence.copy()
    if rv_deformation_fields is not None:
        rv_deformation_fields = list(rv_deformation_fields)
        if len(rv_deformation_fields) != sequence.shape[0]:
            raise ValueError(
                "Expected %d RV deformation fields, got %d"
                % (sequence.shape[0], len(rv_deformation_fields))
            )
    slice_rows = []
    sector_rows = []

    for time_index in range(sequence.shape[0]):
        propagated_rv_frame = None
        if time_index > 0 and rv_deformation_fields is not None:
            propagated_rv_frame = propagate_rv_between_nodeo_fields(
                corrected[time_index - 1] == RV_LABEL,
                previous_field=rv_deformation_fields[time_index - 1],
                current_field=rv_deformation_fields[time_index],
            )
        for slice_index in range(sequence.shape[3]):
            if allowed_slices is not None and not allowed_slices[slice_index]:
                corrected[time_index, :, :, slice_index] = 0
                continue
            before_slice = sequence[time_index, :, :, slice_index]
            if postprocess_mode == "gaussian_contours":
                (
                    after_slice, before_metrics, after_metrics, did_correct,
                    status, sector_summary, rv_summary,
                ) = gaussian_anatomy_contour_slice(
                    before_slice, sigma=anatomy_gaussian_sigma
                )
            else:
                (
                    after_slice,
                    before_metrics,
                    after_metrics,
                    did_correct,
                    status,
                    sector_summary,
                    rv_summary,
                ) = correct_slice(
                    before_slice,
                    n_sectors=n_sectors,
                    window_size=window_size,
                    contour_window=contour_window,
                    pixel_spacing=pixel_spacing,
                    previous_corrected_slice=(
                        corrected[time_index - 1, :, :, slice_index]
                        if time_index > 0
                        else None
                    ),
                    propagated_rv_reference=(
                        propagated_rv_frame[:, :, slice_index]
                        if propagated_rv_frame is not None
                        else None
                    ),
                    rv_neighbor_reference=neighboring_rv_reference(
                        sequence,
                        time_index,
                        slice_index,
                    ),
                    rv_temporal_weight=rv_temporal_weight,
                    rv_temporal_max_area_change=rv_temporal_max_area_change,
                    rv_temporal_max_scale_step=rv_temporal_max_scale_step,
                    rv_closing_radius=rv_closing_radius,
                    rv_max_connection_distance=rv_max_connection_distance,
                    rv_corridor_radius=rv_corridor_radius,
                    rv_min_fragment_area=rv_min_fragment_area,
                    rv_small_area_threshold=rv_small_area_threshold,
                    rv_sdf_sigma=rv_sdf_sigma,
                )
            if enforce_rv_myo_attachment:
                attached_rv, attachment_changed, attachment_status = attach_rv_to_myo(
                    after_slice == RV_LABEL,
                    after_slice == MYO_LABEL,
                    lv_mask=after_slice == LV_LABEL,
                    max_gap=rv_myo_max_gap,
                    min_contact_pixels=rv_myo_min_contact_pixels,
                )
                after_slice = redraw_slice_with_myo_priority(
                    after_slice,
                    attached_rv,
                    after_slice == MYO_LABEL,
                    after_slice == LV_LABEL,
                )
                after_metrics = topology_metrics(after_slice)
                rv_summary["corrected"] = bool(
                    rv_summary["corrected"] or attachment_changed
                )
                rv_summary["rv_myo_attachment_status"] = attachment_status
                rv_summary["rv_myo_contact_pixels"] = rv_myo_contact_pixels(
                    after_slice == RV_LABEL, after_slice == MYO_LABEL
                )
                rv_summary["rv_myo_attached"] = int(
                    rv_summary["rv_myo_contact_pixels"]
                    >= int(rv_myo_min_contact_pixels)
                    or not np.any(after_slice == RV_LABEL)
                    or not np.any(after_slice == MYO_LABEL)
                )
            else:
                rv_summary["rv_myo_attachment_status"] = "disabled"
                rv_summary["rv_myo_contact_pixels"] = rv_myo_contact_pixels(
                    after_slice == RV_LABEL, after_slice == MYO_LABEL
                )
                rv_summary["rv_myo_attached"] = int(
                    rv_summary["rv_myo_contact_pixels"] > 0
                )
            corrected[time_index, :, :, slice_index] = after_slice
            slice_rows.append({
                "time_index": int(time_index),
                "slice_index": int(slice_index),
                "topology_error_before": int(not topology_ok(before_metrics)),
                "topology_error_after": int(not topology_ok(after_metrics)),
                "topology_ok_before": int(topology_ok(before_metrics)),
                "topology_ok_after": int(topology_ok(after_metrics)),
                "sector_interpolated": int(did_correct),
                "status": status,
                "rv_topology_error_before": int(
                    not rv_topology_ok(before_metrics)
                ),
                "rv_topology_error_after": int(
                    not rv_topology_ok(after_metrics)
                ),
                "rv_corrected": int(rv_summary["corrected"]),
                "rv_status": rv_summary["status"],
                "rv_myo_attached": int(rv_summary["rv_myo_attached"]),
                "rv_myo_attachment_status": rv_summary[
                    "rv_myo_attachment_status"
                ],
                "rv_myo_contact_pixels": int(
                    rv_summary["rv_myo_contact_pixels"]
                ),
                "rv_area_target": float(
                    rv_summary["target_count"] * pixel_area
                ),
                "rv_iou_to_clipped_raw": float(rv_summary["iou"]),
                "rv_centroid_shift": float(rv_summary["centroid_shift"]),
                "rv_area_error_ratio": float(
                    rv_summary["area_error_ratio"]
                ),
                "rv_temporal_iou": float(rv_summary["temporal_iou"]),
                "rv_temporal_reference_available": int(
                    rv_summary["temporal_reference_available"]
                ),
                "rv_temporal_reference_shift": float(
                    rv_summary["temporal_reference_shift"]
                ),
                "rv_temporal_reference_scale": float(
                    rv_summary["temporal_reference_scale"]
                ),
                "rv_temporal_reference_method": (
                    rv_summary["temporal_reference_method"]
                ),
                "changed_voxels": int(np.sum(before_slice != after_slice)),
                "rv_area_before": float(np.sum(before_slice == RV_LABEL) * pixel_area),
                "rv_area_after": float(np.sum(after_slice == RV_LABEL) * pixel_area),
                "myo_area_before": float(np.sum(before_slice == MYO_LABEL) * pixel_area),
                "myo_area_after": float(np.sum(after_slice == MYO_LABEL) * pixel_area),
                "lv_area_before": float(np.sum(before_slice == LV_LABEL) * pixel_area),
                "lv_area_after": float(np.sum(after_slice == LV_LABEL) * pixel_area),
                **{
                    "%s_before" % key: value
                    for key, value in before_metrics.items()
                },
                **{
                    "%s_after" % key: value
                    for key, value in after_metrics.items()
                },
            })
            if sector_summary is not None:
                for sector_index in range(n_sectors):
                    sector_rows.append({
                        "time_index": int(time_index),
                        "slice_index": int(slice_index),
                        "sector_index": int(sector_index),
                        "myo_area_integral_before": float(
                            sector_summary["areas_before"][sector_index]
                        ),
                        "myo_area_interpolated": float(
                            sector_summary["areas_target"][sector_index]
                        ),
                        "myo_area_integral_after": float(
                            sector_summary["areas_after"][sector_index]
                        ),
                    })

    return (
        corrected[0] if input_was_3d else corrected,
        slice_rows,
        sector_rows,
    )


SLICE_METRIC_FIELDS = [
    "time_index",
    "slice_index",
    "topology_error_before",
    "topology_error_after",
    "topology_ok_before",
    "topology_ok_after",
    "sector_interpolated",
    "status",
    "rv_topology_error_before",
    "rv_topology_error_after",
    "rv_corrected",
    "rv_status",
    "rv_myo_attached",
    "rv_myo_attachment_status",
    "rv_myo_contact_pixels",
    "rv_area_target",
    "rv_iou_to_clipped_raw",
    "rv_centroid_shift",
    "rv_area_error_ratio",
    "rv_temporal_iou",
    "rv_temporal_reference_available",
    "rv_temporal_reference_shift",
    "rv_temporal_reference_scale",
    "rv_temporal_reference_method",
    "changed_voxels",
    "rv_area_before",
    "rv_area_after",
    "myo_area_before",
    "myo_area_after",
    "lv_area_before",
    "lv_area_after",
    "rv_betti0_before",
    "rv_betti1_before",
    "myo_betti0_before",
    "myo_betti1_before",
    "lv_betti0_before",
    "lv_betti1_before",
    "epi_betti0_before",
    "epi_betti1_before",
    "rv_betti0_after",
    "rv_betti1_after",
    "myo_betti0_after",
    "myo_betti1_after",
    "lv_betti0_after",
    "lv_betti1_after",
    "epi_betti0_after",
    "epi_betti1_after",
]

SECTOR_METRIC_FIELDS = [
    "time_index",
    "slice_index",
    "sector_index",
    "myo_area_integral_before",
    "myo_area_interpolated",
    "myo_area_integral_after",
]


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_gif_background_frames(background_dir, expected_frames):
    """Load NODEO warped_t*.nii.gz volumes used as optional GIF backgrounds."""
    paths = sorted(glob.glob(os.path.join(background_dir, "warped_t*.nii.gz")))
    if len(paths) != int(expected_frames):
        raise ValueError(
            "Expected %d warped_t*.nii.gz backgrounds, found %d in %s"
            % (expected_frames, len(paths), background_dir)
        )
    frames = [nib.load(path).get_fdata().astype(np.float32) for path in paths]
    return np.stack(frames, axis=0)


def load_gif_fixed_frames(fixed_dir, expected_frames):
    """Load fixed_t* MRI and optional fixed_label_t* ground-truth volumes."""
    fixed_paths = sorted(glob.glob(os.path.join(fixed_dir, "fixed_t*.nii.gz")))
    fixed_paths = [
        path for path in fixed_paths
        if "fixed_label_t" not in os.path.basename(path)
    ]
    if len(fixed_paths) != int(expected_frames):
        raise ValueError(
            "Expected %d fixed_t*.nii.gz frames, found %d in %s"
            % (expected_frames, len(fixed_paths), fixed_dir)
        )
    frames = [
        nib.load(path).get_fdata().astype(np.float32)
        for path in fixed_paths
    ]
    labels = []
    for frame_index, fixed_path in enumerate(fixed_paths, start=1):
        label_path = os.path.join(
            fixed_dir,
            "fixed_label_t%03d.nii.gz" % frame_index,
        )
        if os.path.exists(label_path):
            label = nib.load(label_path).get_fdata().astype(np.int16)
        else:
            label = np.zeros_like(frames[frame_index - 1], dtype=np.int16)
        labels.append(label)
    return np.stack(frames, axis=0), np.stack(labels, axis=0)


def upscale_rgb(image, scale):
    scale = int(scale)
    if scale < 1:
        raise ValueError("GIF scale must be at least 1, got %d" % scale)
    if scale == 1:
        return image
    return np.repeat(np.repeat(image, scale, axis=0), scale, axis=1)


def save_sector_correction_gif(
        before_labels,
        corrected_labels,
        output,
        slice_index=None,
        background_frames=None,
        fixed_frames=None,
        fixed_labels=None,
        duration=0.35,
        scale=4):
    """Write PREDICTED, CORRECTED, and optional FIXED temporal GIF columns."""
    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise ImportError(
            "Please install imageio to write GIF files: pip install imageio"
        ) from exc

    from VisualizeRegistrationGIF import (
        add_label_rgb,
        colorize_label,
        overlay_label,
        scale_to_uint8_stack,
    )

    before_labels = np.asarray(before_labels, dtype=np.int16)
    corrected_labels = np.asarray(corrected_labels, dtype=np.int16)
    if before_labels.ndim == 3:
        before_labels = before_labels[np.newaxis]
    if corrected_labels.ndim == 3:
        corrected_labels = corrected_labels[np.newaxis]
    if before_labels.ndim != 4 or corrected_labels.ndim != 4:
        raise ValueError("GIF labels must have shape [T,X,Y,Z] or [X,Y,Z]")
    if before_labels.shape != corrected_labels.shape:
        raise ValueError(
            "Before/corrected GIF label shapes differ: %s versus %s"
            % (before_labels.shape, corrected_labels.shape)
        )

    if slice_index is None:
        slice_index = before_labels.shape[3] // 2
    slice_index = int(slice_index)
    if slice_index < 0 or slice_index >= before_labels.shape[3]:
        raise ValueError(
            "GIF slice %d is outside [0, %d)"
            % (slice_index, before_labels.shape[3])
        )

    background_slices = None
    if background_frames is not None:
        background_frames = np.asarray(background_frames, dtype=np.float32)
        if background_frames.shape != before_labels.shape:
            raise ValueError(
                "GIF background shape %s does not match labels %s"
                % (background_frames.shape, before_labels.shape)
            )
        background_slices = scale_to_uint8_stack([
            background_frames[time_index, :, :, slice_index]
            for time_index in range(background_frames.shape[0])
        ])

    fixed_slices = None
    if fixed_frames is not None:
        fixed_frames = np.asarray(fixed_frames, dtype=np.float32)
        if fixed_frames.shape != before_labels.shape:
            raise ValueError(
                "GIF fixed-frame shape %s does not match labels %s"
                % (fixed_frames.shape, before_labels.shape)
            )
        fixed_slices = scale_to_uint8_stack([
            fixed_frames[time_index, :, :, slice_index]
            for time_index in range(fixed_frames.shape[0])
        ])
        if fixed_labels is None:
            fixed_labels = np.zeros_like(before_labels, dtype=np.int16)
        fixed_labels = np.asarray(fixed_labels, dtype=np.int16)
        if fixed_labels.shape != before_labels.shape:
            raise ValueError(
                "GIF fixed-label shape %s does not match labels %s"
                % (fixed_labels.shape, before_labels.shape)
            )

    gif_frames = []
    gap = max(6, 2 * int(scale))
    for time_index in range(before_labels.shape[0]):
        before_slice = before_labels[time_index, :, :, slice_index]
        corrected_slice = corrected_labels[time_index, :, :, slice_index]
        if background_slices is None:
            before_rgb = colorize_label(before_slice, before_slice.shape)
            corrected_rgb = colorize_label(corrected_slice, corrected_slice.shape)
        else:
            gray = background_slices[time_index]
            base_rgb = np.stack([gray] * 3, axis=-1)
            before_rgb = overlay_label(
                base_rgb,
                before_slice,
                alpha=1.0,
                contour_only=True,
            )
            corrected_rgb = overlay_label(
                base_rgb,
                corrected_slice,
                alpha=1.0,
                contour_only=True,
            )

        before_tile = add_label_rgb(
            upscale_rgb(before_rgb, scale),
            "PREDICTED",
        )
        corrected_tile = add_label_rgb(
            upscale_rgb(corrected_rgb, scale),
            "CORRECTED",
        )
        tiles = [before_tile, corrected_tile]
        if fixed_slices is not None:
            fixed_gray = fixed_slices[time_index]
            fixed_rgb = np.stack([fixed_gray] * 3, axis=-1)
            fixed_label = fixed_labels[
                time_index,
                :,
                :,
                slice_index,
            ]
            if np.any(fixed_label):
                fixed_rgb = overlay_label(
                    fixed_rgb,
                    fixed_label,
                    alpha=1.0,
                    contour_only=True,
                )
            fixed_tile = add_label_rgb(
                upscale_rgb(fixed_rgb, scale),
                "FIXED",
            )
            tiles.append(fixed_tile)

        frame_height = max(tile.shape[0] for tile in tiles)
        frame_width = sum(tile.shape[1] for tile in tiles)
        frame_width += gap * (len(tiles) - 1)
        frame = np.zeros(
            (
                frame_height,
                frame_width,
                3,
            ),
            dtype=np.uint8,
        )
        start = 0
        for tile in tiles:
            frame[:tile.shape[0], start:start + tile.shape[1]] = tile
            start += tile.shape[1] + gap
        gif_frames.append(frame)

    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    imageio.mimsave(output, gif_frames, duration=float(duration), loop=0)
    return output, len(gif_frames), slice_index


def infer_pixel_spacing(image, input_was_3d):
    """Infer the repository's in-plane [X,Y] spacing from the NIfTI header."""
    zooms = tuple(float(value) for value in image.header.get_zooms())
    axes = (0, 1) if input_was_3d else (1, 2)
    spacing = tuple(zooms[axis] for axis in axes)
    if min(spacing) <= 0:
        return 1.0, 1.0
    return spacing


def load_nodeo_deformation_fields(directory, expected_frames, spatial_shape):
    """Load the source-to-target NODEO fields used for temporal RV propagation."""
    paths = sorted(glob.glob(os.path.join(directory, "df_t*.nii.gz")))
    if len(paths) == expected_frames - 1:
        # Prepend zero displacement field for frame 0 (ED)
        sample = nib.load(paths[0]).get_fdata()
        norm_sample = normalize_deformation_field(sample, spatial_shape=spatial_shape)
        zero_field = np.zeros_like(norm_sample)
        return [zero_field] + [
            normalize_deformation_field(
                nib.load(path).get_fdata(),
                spatial_shape=spatial_shape,
            )
            for path in paths
        ]
    elif len(paths) == int(expected_frames):
        return [
            normalize_deformation_field(
                nib.load(path).get_fdata(),
                spatial_shape=spatial_shape,
            )
            for path in paths
        ]
    else:
        print(
            "[WARN] Found %d df_t*.nii.gz fields for %d label frames in %s; "
            "falling back to Myo/LV anchor-affine propagation for RV."
            % (len(paths), expected_frames, directory)
        )
        return None


def run_file(config):
    image = nib.load(config.input)
    labels = image.get_fdata().astype(np.int16)
    input_was_3d = labels.ndim == 3
    reordered_4d = False
    if labels.ndim == 4:
        # Check if shape is (X, Y, Z, T) where axis 3 is T and axis 2 is Z.
        # In NODEO, Z (number of 2D slices) is typically smaller than X and Y (e.g. Z=10 vs X=73, Y=67).
        # If axis 2 is Z and axis 3 is T (e.g. 73, 67, 10, 30), move T (axis 3) to front.
        # If axis 0 is T and axis 3 is Z (e.g. 30, 73, 67, 10), it is already (T, X, Y, Z).
        if labels.shape[2] < labels.shape[0] and labels.shape[2] < labels.shape[1]:
            # Axis 2 is Z, axis 3 is T: (X, Y, Z, T) -> move T to front
            labels = np.moveaxis(labels, -1, 0)
            reordered_4d = True
        # Otherwise labels is already (T, X, Y, Z) where axis 3 is Z.

    if config.pixel_spacing is None:
        pixel_spacing = infer_pixel_spacing(image, input_was_3d)
    else:
        pixel_spacing = tuple(config.pixel_spacing)

    allowed_slices = None
    if config.labelled_slice_mask is not None:
        allowed_slices = np.asarray(
            np.load(config.labelled_slice_mask), dtype=bool
        ).reshape(-1)
        expected_z = labels.shape[-1]
        if allowed_slices.size != expected_z:
            raise ValueError(
                "Labelled-slice mask %s has length %d, expected %d."
                % (config.labelled_slice_mask, allowed_slices.size, expected_z)
            )
        print(
            "Sector/RV correction restricted to source-labelled Z slices:",
            np.flatnonzero(allowed_slices).tolist(),
        )

    rv_deformation_fields = None
    if not input_was_3d and config.postprocess_mode == "sector":
        deformation_dir = config.rv_deformation_dir
        if deformation_dir is None:
            candidate_dir = os.path.dirname(os.path.abspath(config.input))
            candidate_paths = glob.glob(
                os.path.join(candidate_dir, "df_t*.nii.gz")
            )
            if len(candidate_paths) in (labels.shape[0], labels.shape[0] - 1):
                deformation_dir = candidate_dir
        if deformation_dir is not None:
            rv_deformation_fields = load_nodeo_deformation_fields(
                deformation_dir,
                expected_frames=labels.shape[0],
                spatial_shape=labels.shape[1:],
            )

    corrected, slice_rows, sector_rows = correct_label_sequence(
        labels,
        n_sectors=config.n_sectors,
        window_size=config.window_size,
        contour_window=config.contour_window,
        rv_closing_radius=config.rv_closing_radius,
        rv_max_connection_distance=config.rv_max_connection_distance,
        rv_corridor_radius=config.rv_corridor_radius,
        rv_min_fragment_area=config.rv_min_fragment_area,
        rv_small_area_threshold=config.rv_small_area_threshold,
        rv_sdf_sigma=config.rv_sdf_sigma,
        rv_temporal_weight=config.rv_temporal_weight,
        rv_temporal_max_area_change=config.rv_temporal_max_area_change,
        rv_temporal_max_scale_step=config.rv_temporal_max_scale_step,
        rv_deformation_fields=rv_deformation_fields,
        pixel_spacing=pixel_spacing,
        allowed_slices=allowed_slices,
        postprocess_mode=config.postprocess_mode,
        anatomy_gaussian_sigma=config.anatomy_gaussian_sigma,
        enforce_rv_myo_attachment=config.enforce_rv_myo_attachment,
        rv_myo_max_gap=config.rv_myo_max_gap,
        rv_myo_min_contact_pixels=config.rv_myo_min_contact_pixels,
    )

    os.makedirs(config.output_dir, exist_ok=True)
    output_path = os.path.join(config.output_dir, config.output_name)
    save_data = np.moveaxis(corrected, 0, -1) if reordered_4d else corrected
    nib.save(
        nib.Nifti1Image(save_data.astype(np.int16), image.affine, image.header),
        output_path,
    )
    slice_metrics_path = os.path.join(
        config.output_dir,
        "sector_topology_slice_metrics.csv",
    )
    sector_metrics_path = os.path.join(
        config.output_dir,
        "sector_area_interpolation_metrics.csv",
    )
    write_csv(slice_metrics_path, slice_rows, SLICE_METRIC_FIELDS)
    write_csv(sector_metrics_path, sector_rows, SECTOR_METRIC_FIELDS)

    gif_outputs = []
    if config.save_gif:
        expected_frames = 1 if input_was_3d else labels.shape[0]
        background_frames = None
        if config.gif_background_dir is not None:
            background_frames = load_gif_background_frames(
                config.gif_background_dir,
                expected_frames=expected_frames,
            )
        fixed_frames = None
        fixed_labels = None
        fixed_dir = config.gif_fixed_dir
        if fixed_dir is None and config.gif_background_dir is not None:
            inferred_fixed = glob.glob(
                os.path.join(config.gif_background_dir, "fixed_t*.nii.gz")
            )
            inferred_fixed = [
                path for path in inferred_fixed
                if "fixed_label_t" not in os.path.basename(path)
            ]
            if len(inferred_fixed) == expected_frames:
                fixed_dir = config.gif_background_dir
        if fixed_dir is not None:
            fixed_frames, fixed_labels = load_gif_fixed_frames(
                fixed_dir,
                expected_frames=expected_frames,
            )
        if config.gif_all_slices:
            gif_output_dir = (
                config.gif_output_dir
                if config.gif_output_dir is not None
                else os.path.join(config.output_dir, "all_slices")
            )
            os.makedirs(gif_output_dir, exist_ok=True)
            slice_indices = (
                np.flatnonzero(allowed_slices).tolist()
                if allowed_slices is not None
                else [
                    index for index in range(labels.shape[-1])
                    if np.any(labels[:, :, :, index] > 0)
                ]
            )
            for slice_index in slice_indices:
                gif_path = os.path.join(
                    gif_output_dir,
                    "slice_%02d.gif" % slice_index,
                )
                save_sector_correction_gif(
                    labels,
                    corrected,
                    gif_path,
                    slice_index=slice_index,
                    background_frames=background_frames,
                    fixed_frames=fixed_frames,
                    fixed_labels=fixed_labels,
                    duration=config.gif_duration,
                    scale=config.gif_scale,
                )
                gif_outputs.append((gif_path, slice_index))
        else:
            gif_path = (
                config.gif_output
                if config.gif_output is not None
                else os.path.join(
                    config.output_dir,
                    "nodeo_sector_correction.gif",
                )
            )
            _, _, gif_slice = save_sector_correction_gif(
                labels,
                corrected,
                gif_path,
                slice_index=config.gif_slice,
                background_frames=background_frames,
                fixed_frames=fixed_frames,
                fixed_labels=fixed_labels,
                duration=config.gif_duration,
                scale=config.gif_scale,
            )
            gif_outputs.append((gif_path, gif_slice))

    total = len(slice_rows)
    before_errors = sum(row["topology_error_before"] for row in slice_rows)
    after_errors = sum(row["topology_error_after"] for row in slice_rows)
    rv_before_errors = sum(
        row["rv_topology_error_before"] for row in slice_rows
    )
    rv_after_errors = sum(
        row["rv_topology_error_after"] for row in slice_rows
    )
    interpolated = sum(row["sector_interpolated"] for row in slice_rows)
    print("Corrected labels:", output_path)
    print("Slice metrics:", slice_metrics_path)
    print("Sector metrics:", sector_metrics_path)
    print(
        "RV temporal propagation:",
        "NODEO deformation fields"
        if rv_deformation_fields is not None
        else "Myo/LV anchor-affine fallback",
    )
    if gif_outputs:
        if config.gif_all_slices:
            print(
                "Correction GIFs:",
                len(gif_outputs),
                "files in:",
                os.path.dirname(gif_outputs[0][0]),
            )
        else:
            gif_path, gif_slice = gif_outputs[0]
            print(
                "Correction GIF:",
                gif_path,
                "frames:",
                expected_frames,
                "slice:",
                gif_slice,
            )
    print(
        "Slices:",
        total,
        "topology_errors_before:",
        before_errors,
        "topology_errors_after:",
        after_errors,
        "rv_topology_errors_before:",
        rv_before_errors,
        "rv_topology_errors_after:",
        rv_after_errors,
        "sector_interpolated:",
        interpolated,
    )


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description=(
            "NODEO label topology detection followed by unconditional "
            "per-frame, per-slice sector-area interpolation."
        )
    )
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--postprocess_mode",
        choices=["sector", "gaussian_contours"],
        default="sector",
        help=(
            "'sector' uses sector-area reconstruction and temporal RV repair; "
            "'gaussian_contours' only smooths MYO/RV contours, fills LV from "
            "the MYO cavity, and fills RV holes."
        ),
    )
    parser.add_argument(
        "--anatomy_gaussian_sigma",
        type=float,
        default=0.8,
        help="Signed-distance Gaussian sigma in pixels for MYO and RV contours.",
    )
    parser.add_argument(
        "--no_rv_myo_attachment",
        action="store_false",
        dest="enforce_rv_myo_attachment",
        help="Disable the final RV-to-MYO attachment constraint.",
    )
    parser.set_defaults(enforce_rv_myo_attachment=True)
    parser.add_argument(
        "--rv_myo_max_gap",
        type=int,
        default=0,
        help=(
            "Maximum pixel gap bridged from RV to MYO; 0 means unlimited and "
            "therefore enforces attachment whenever both labels exist."
        ),
    )
    parser.add_argument(
        "--rv_myo_min_contact_pixels",
        type=int,
        default=8,
        help=(
            "Minimum number of RV pixels sharing a 4-neighbor boundary with "
            "MYO after correction."
        ),
    )
    parser.add_argument(
        "--labelled_slice_mask",
        "--labeled_slice_mask",
        type=str,
        default=None,
        dest="labelled_slice_mask",
        help=(
            "Optional .npy Boolean Z-slice mask. Disallowed slices remain "
            "background and are skipped by contour/RV/MYO correction."
        ),
    )
    parser.add_argument(
        "--output_name",
        type=str,
        default="warped_labels_sequence_sector_corrected.nii.gz",
    )
    parser.add_argument("--n_sectors", type=int, default=72)
    parser.add_argument(
        "--window_size",
        "--sector_window",
        dest="window_size",
        type=int,
        default=7,
        help="Number N of circular neighboring sectors used for every interpolation.",
    )
    parser.add_argument(
        "--pixel_spacing",
        type=float,
        nargs=2,
        default=None,
        metavar=("SPACING_X", "SPACING_Y"),
        help=(
            "In-plane spacing used by the area integral. "
            "Defaults to the NIfTI header spacing."
        ),
    )
    parser.add_argument(
        "--contour_window",
        type=int,
        default=None,
        help=(
            "Circular sector window for smoothing inner/outer Myo contours. "
            "Defaults to --window_size."
        ),
    )
    parser.add_argument(
        "--rv_closing_radius",
        type=int,
        default=1,
        help="Local binary-closing radius for the selected RV component.",
    )
    parser.add_argument(
        "--rv_max_connection_distance",
        type=int,
        default=3,
        help="Maximum local 8-connected gap used to join supported RV fragments.",
    )
    parser.add_argument(
        "--rv_corridor_radius",
        type=int,
        default=2,
        help="Radius of the narrow allowed corridor around the raw RV.",
    )
    parser.add_argument(
        "--rv_min_fragment_area",
        type=int,
        default=2,
        help="Minimum RV fragment size eligible for a local connection.",
    )
    parser.add_argument(
        "--rv_small_area_threshold",
        type=int,
        default=30,
        help=(
            "RV masks below this pixel count skip geodesic/SDF processing "
            "and retain only the neighbor-supported primary component."
        ),
    )
    parser.add_argument(
        "--rv_sdf_sigma",
        type=float,
        default=0.5,
        help="Conservative Gaussian sigma for local signed-distance smoothing.",
    )
    parser.add_argument(
        "--rv_temporal_weight",
        type=float,
        default=0.85,
        help=(
            "Weight of the propagated corrected RV from frame t-1 when "
            "reconstructing RV at frame t."
        ),
    )
    parser.add_argument(
        "--rv_temporal_max_area_change",
        type=float,
        default=0.15,
        help="Maximum fractional RV area change allowed between adjacent frames.",
    )
    parser.add_argument(
        "--rv_temporal_max_scale_step",
        type=float,
        default=0.15,
        help=(
            "Maximum per-frame affine scale change inferred from the "
            "Myo/LV anchor."
        ),
    )
    parser.add_argument(
        "--rv_deformation_dir",
        type=str,
        default=None,
        help=(
            "Directory containing df_t*.nii.gz for sequential RV propagation. "
            "Defaults to the input label directory when the field count matches."
        ),
    )
    parser.add_argument(
        "--save_gif",
        action="store_true",
        help="Write a temporal PREDICTED-versus-CORRECTED GIF.",
    )
    parser.add_argument(
        "--gif_output",
        type=str,
        default=None,
        help="GIF path. Defaults to OUTPUT_DIR/nodeo_sector_correction.gif.",
    )
    parser.add_argument(
        "--gif_all_slices",
        action="store_true",
        help=(
            "Write one GIF per Z slice after a single correction run. "
            "This avoids repeating deformation propagation for every slice."
        ),
    )
    parser.add_argument(
        "--gif_output_dir",
        type=str,
        default=None,
        help=(
            "Output directory used with --gif_all_slices. "
            "Defaults to OUTPUT_DIR/all_slices."
        ),
    )
    parser.add_argument(
        "--gif_background_dir",
        type=str,
        default=None,
        help=(
            "Optional NODEO result directory containing warped_t*.nii.gz. "
            "When omitted, the GIF shows standalone color label masks."
        ),
    )
    parser.add_argument(
        "--gif_fixed_dir",
        type=str,
        default=None,
        help=(
            "Optional directory containing fixed_t*.nii.gz MRI frames and "
            "fixed_label_t*.nii.gz labels when available. When omitted, "
            "--gif_background_dir is auto-detected."
        ),
    )
    parser.add_argument(
        "--gif_slice",
        type=int,
        default=None,
        help="Z slice shown in the GIF. Defaults to the middle slice.",
    )
    parser.add_argument("--gif_duration", type=float, default=0.35)
    parser.add_argument(
        "--gif_scale",
        type=int,
        default=4,
        help="Nearest-neighbor display scale used to make small ROI labels readable.",
    )
    return parser


if __name__ == "__main__":
    run_file(build_argument_parser().parse_args())
