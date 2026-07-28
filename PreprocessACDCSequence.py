import argparse
import glob
import os
import re
import struct
import zlib

import nibabel as nib
import numpy as np
from scipy import ndimage


def normalize_frame(frame):
    foreground = frame[np.abs(frame) > 0]
    if foreground.size == 0:
        foreground = frame.reshape(-1)
    mean = foreground.mean()
    std = foreground.std()
    if std < 1e-6:
        return frame.astype(np.float32)
    return ((frame - mean) / std).astype(np.float32)


def bbox_from_mask(mask, shape, margin=8):
    coords = np.argwhere(mask)
    if coords.size == 0:
        start = np.zeros(3, dtype=np.int32)
        stop = np.asarray(shape[:3], dtype=np.int32)
    else:
        start = np.maximum(coords.min(axis=0) - margin, 0).astype(np.int32)
        stop = np.minimum(coords.max(axis=0) + margin + 1, shape[:3]).astype(np.int32)
    return start, stop


def crop_with_bbox(volume, start, stop):
    slices = tuple(slice(int(start[i]), int(stop[i])) for i in range(3))
    return volume[slices + (slice(None),)]


def crop_foreground_roi_4d(volume, margin=8, foreground_threshold=0.0):
    mask = np.any(np.abs(volume) > foreground_threshold, axis=3)
    start, stop = bbox_from_mask(mask, volume.shape, margin=margin)
    return crop_with_bbox(volume, start, stop), start, stop


def find_acdc_gt_paths(image_path):
    patient_dir = os.path.dirname(image_path)
    patient_id = patient_id_from_path(image_path)
    return sorted(glob.glob(os.path.join(patient_dir, "%s_frame*_gt.nii.gz" % patient_id)))


def resample_spatial(data, zoom_factors, order):
    if zoom_factors is None:
        return data
    if data.ndim == 3:
        return ndimage.zoom(data, zoom_factors, order=order)
    if data.ndim == 4:
        return ndimage.zoom(data, tuple(zoom_factors) + (1.0,), order=order)
    raise ValueError("Expected 3D or 4D data for spatial resampling, got %s" % (data.shape,))


def label_mask_from_gt(path, labels, expected_shape, time_axis=-1, resample_zoom=None):
    data = nib.load(path).get_fdata()
    if data.ndim == 4:
        data = np.moveaxis(data, time_axis, -1)
        data = resample_spatial(data, resample_zoom, order=0)
        mask = np.any(np.isin(data, labels), axis=3)
    elif data.ndim == 3:
        data = resample_spatial(data, resample_zoom, order=0)
        mask = np.isin(data, labels)
    else:
        raise ValueError("Expected a 3D or 4D label NIfTI, got shape %s from %s" % (data.shape, path))

    if tuple(mask.shape[:3]) != tuple(expected_shape[:3]):
        raise ValueError("Label shape %s does not match image shape %s for %s" % (mask.shape, expected_shape[:3], path))
    return mask


def crop_label_roi_4d(volume, label_paths, labels, margin=8, time_axis=-1, resample_zoom=None):
    masks = [
        label_mask_from_gt(path, labels, volume.shape, time_axis=time_axis, resample_zoom=resample_zoom)
        for path in label_paths
    ]
    if len(masks) == 0:
        return None, None, None
    mask = np.any(np.stack(masks, axis=0), axis=0)
    if not np.any(mask):
        return None, None, None
    start, stop = bbox_from_mask(mask, volume.shape, margin=margin)
    return crop_with_bbox(volume, start, stop), start, stop


def scale_to_uint8(image):
    image = image.astype(np.float32)
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return np.zeros(image.shape, dtype=np.uint8)
    lo, hi = np.percentile(finite, [1, 99])
    if hi <= lo:
        hi = lo + 1.0
    image = np.clip((image - lo) / (hi - lo), 0.0, 1.0)
    return (image * 255).astype(np.uint8)


def write_png(path, image):
    if image.ndim == 2:
        color_type = 0
        raw = b"".join(b"\x00" + image[i].tobytes() for i in range(image.shape[0]))
    elif image.ndim == 3 and image.shape[2] == 3:
        color_type = 2
        raw = b"".join(b"\x00" + image[i].tobytes() for i in range(image.shape[0]))
    else:
        raise ValueError("Expected HxW or HxWx3 image, got %s" % (image.shape,))

    height, width = image.shape[:2]

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9))
    png += chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def draw_roi_box(rgb, roi_start, roi_stop):
    x0, y0 = int(roi_start[0]), int(roi_start[1])
    x1, y1 = int(roi_stop[0]) - 1, int(roi_stop[1]) - 1
    x0 = max(0, min(rgb.shape[0] - 1, x0))
    x1 = max(0, min(rgb.shape[0] - 1, x1))
    y0 = max(0, min(rgb.shape[1] - 1, y0))
    y1 = max(0, min(rgb.shape[1] - 1, y1))
    rgb[x0:x1 + 1, y0] = [255, 0, 0]
    rgb[x0:x1 + 1, y1] = [255, 0, 0]
    rgb[x0, y0:y1 + 1] = [255, 0, 0]
    rgb[x1, y0:y1 + 1] = [255, 0, 0]
    return rgb


def make_pair_panel(original_slice, cropped_slice, roi_start, roi_stop):
    original = np.stack([scale_to_uint8(original_slice)] * 3, axis=-1)
    cropped = np.stack([scale_to_uint8(cropped_slice)] * 3, axis=-1)
    original = draw_roi_box(original, roi_start, roi_stop)

    gap = 8
    height = max(original.shape[0], cropped.shape[0])
    width = original.shape[1] + gap + cropped.shape[1]
    panel = np.zeros((height, width, 3), dtype=np.uint8)
    panel[:original.shape[0], :original.shape[1]] = original
    x_offset = original.shape[1] + gap
    panel[:cropped.shape[0], x_offset:x_offset + cropped.shape[1]] = cropped
    return panel


def save_roi_preview(volume, cropped, roi_start, roi_stop, output_path, preview_frames=4):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    num_frames = volume.shape[3]
    frame_ids = np.linspace(0, num_frames - 1, min(preview_frames, num_frames)).round().astype(int)
    z_global = int((roi_start[2] + roi_stop[2] - 1) // 2)
    z_local = int((roi_stop[2] - roi_start[2] - 1) // 2)

    panels = []
    for frame_idx in frame_ids:
        original_slice = volume[:, :, z_global, frame_idx]
        cropped_slice = cropped[:, :, z_local, frame_idx]
        panels.append(make_pair_panel(original_slice, cropped_slice, roi_start, roi_stop))

    gap = 8
    height = sum(panel.shape[0] for panel in panels) + gap * (len(panels) - 1)
    width = max(panel.shape[1] for panel in panels)
    montage = np.zeros((height, width, 3), dtype=np.uint8)
    y = 0
    for panel in panels:
        montage[y:y + panel.shape[0], :panel.shape[1]] = panel
        y += panel.shape[0] + gap
    write_png(output_path, montage)


def preprocess_acdc_4d(path, time_axis=-1, roi_margin=8, foreground_threshold=0.0,
                       max_frames=None, preview_path=None, preview_frames=4,
                       roi_source="labels", roi_labels=None, label_paths=None,
                       target_xy_spacing=None):
    img = nib.load(path)
    volume = img.get_fdata().astype(np.float32)
    if volume.ndim != 4:
        raise ValueError("Expected a 4D NIfTI volume, got shape %s from %s" % (volume.shape, path))

    original_spacing = np.asarray(img.header.get_zooms()[:3], dtype=np.float32)
    voxel_spacing = original_spacing.copy()
    resample_zoom = None
    volume = np.moveaxis(volume, time_axis, -1)
    if target_xy_spacing is not None:
        target_xy_spacing = np.asarray(target_xy_spacing, dtype=np.float32)
        if target_xy_spacing.size != 2 or np.any(target_xy_spacing <= 0):
            raise ValueError("target_xy_spacing must contain two positive values")
        resample_zoom = (
            float(original_spacing[0] / target_xy_spacing[0]),
            float(original_spacing[1] / target_xy_spacing[1]),
            1.0,
        )
        volume = resample_spatial(volume, resample_zoom, order=1).astype(np.float32)
        voxel_spacing[:2] = target_xy_spacing

    if max_frames is not None:
        volume = volume[..., :max_frames]

    roi_labels = [1, 2, 3] if roi_labels is None else roi_labels
    label_paths = find_acdc_gt_paths(path) if label_paths is None else label_paths
    used_roi_source = roi_source

    if roi_source == "labels":
        cropped, roi_start, roi_stop = crop_label_roi_4d(
            volume,
            label_paths=label_paths,
            labels=roi_labels,
            margin=roi_margin,
            time_axis=time_axis,
            resample_zoom=resample_zoom,
        )
        if cropped is None:
            used_roi_source = "foreground"
            print("Warning: no LV/RV/MYO labels found for %s; falling back to foreground ROI." % path)
            cropped, roi_start, roi_stop = crop_foreground_roi_4d(
                volume,
                margin=roi_margin,
                foreground_threshold=foreground_threshold,
            )
    elif roi_source == "foreground":
        cropped, roi_start, roi_stop = crop_foreground_roi_4d(
            volume,
            margin=roi_margin,
            foreground_threshold=foreground_threshold,
        )
    else:
        raise ValueError("roi_source must be 'labels' or 'foreground', got %s" % roi_source)

    if preview_path is not None:
        save_roi_preview(volume, cropped, roi_start, roi_stop, preview_path, preview_frames=preview_frames)
    frames = [normalize_frame(cropped[..., i]) for i in range(cropped.shape[3])]
    sequence = np.stack(frames, axis=0).astype(np.float32)
    return (
        sequence,
        roi_start,
        roi_stop,
        np.asarray(volume.shape[:3], dtype=np.int32),
        used_roi_source,
        label_paths,
        original_spacing,
        voxel_spacing,
        resample_zoom,
    )


def iter_patient_paths(patterns):
    paths = []
    for pattern in patterns:
        paths.extend(glob.glob(pattern))
    return sorted(set(paths))


def patient_id_from_path(path):
    name = os.path.basename(path)
    if name.endswith("_4d.nii.gz"):
        return name[:-len("_4d.nii.gz")]
    if name.endswith(".nii.gz"):
        return name[:-len(".nii.gz")]
    return os.path.splitext(name)[0]


def read_acdc_info(image_path):
    info_path = os.path.join(os.path.dirname(image_path), "Info.cfg")
    info = {}
    if not os.path.exists(info_path):
        return info
    with open(info_path, "r") as f:
        for line in f:
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            info[key.strip()] = value.strip()
    return info


def frame_index0_from_info(info, key):
    if key not in info:
        return -1
    return int(info[key]) - 1


def frame_index0_from_label_path(path):
    match = re.search(r"_frame(\d+)_gt\.nii(?:\.gz)?$", os.path.basename(path))
    if match is None:
        return -1
    return int(match.group(1)) - 1


def build_cropped_label_sequence(label_paths, labels_shape, roi_start, roi_stop, max_frames=None,
                                 resample_zoom=None):
    num_frames = labels_shape[-1]
    if max_frames is not None:
        num_frames = min(num_frames, max_frames)
    cropped_shape = tuple(int(roi_stop[i] - roi_start[i]) for i in range(3))
    label_sequence = np.zeros((num_frames,) + cropped_shape, dtype=np.int16)
    label_available = np.zeros(num_frames, dtype=bool)
    slices = tuple(slice(int(roi_start[i]), int(roi_stop[i])) for i in range(3))

    for label_path in label_paths:
        frame_idx = frame_index0_from_label_path(label_path)
        if frame_idx < 0 or frame_idx >= num_frames:
            continue
        label_data = nib.load(label_path).get_fdata().astype(np.int16)
        if label_data.ndim == 4:
            label_data = np.squeeze(label_data)
        label_data = resample_spatial(label_data, resample_zoom, order=0).astype(np.int16)
        if label_data.ndim != 3:
            continue
        label_sequence[frame_idx] = label_data[slices]
        label_available[frame_idx] = True

    return label_sequence, label_available


def main(config):
    if config.single_file is not None:
        patient_paths = [config.single_file]
    else:
        patient_paths = iter_patient_paths(config.acdc_patterns)
    if config.max_patients is not None:
        patient_paths = patient_paths[:config.max_patients]
    if len(patient_paths) == 0:
        raise FileNotFoundError("No 4D NIfTI files matched: %s" % config.acdc_patterns)

    os.makedirs(config.output_dir, exist_ok=True)
    for patient_path in patient_paths:
        patient_id = patient_id_from_path(patient_path)
        acdc_info = read_acdc_info(patient_path)
        (
            sequence,
            roi_start,
            roi_stop,
            original_shape,
            used_roi_source,
            label_paths,
            original_spacing,
            voxel_spacing,
            resample_zoom,
        ) = preprocess_acdc_4d(
            patient_path,
            time_axis=config.time_axis,
            roi_margin=config.roi_margin,
            foreground_threshold=config.foreground_threshold,
            max_frames=config.max_frames,
            preview_path=os.path.join(config.preview_dir, "%s_roi_preview.png" % patient_id) if config.preview_dir else None,
            preview_frames=config.preview_frames,
            roi_source=config.roi_source,
            roi_labels=config.roi_labels,
            label_paths=config.label_paths,
            target_xy_spacing=config.target_xy_spacing,
        )
        label_sequence, label_available = build_cropped_label_sequence(
            label_paths=label_paths,
            labels_shape=sequence.shape[1:] + (sequence.shape[0],),
            roi_start=roi_start,
            roi_stop=roi_stop,
            max_frames=config.max_frames,
            resample_zoom=resample_zoom,
        )
        output_path = os.path.join(config.output_dir, "%s_sequence.npz" % patient_id)
        np.savez_compressed(
            output_path,
            sequence=sequence,
            patient_id=patient_id,
            source_path=patient_path,
            roi_start=roi_start,
            roi_stop=roi_stop,
            original_shape=original_shape,
            original_voxel_spacing=original_spacing,
            voxel_spacing=voxel_spacing,
            roi_source=used_roi_source,
            roi_labels=np.asarray(config.roi_labels, dtype=np.int32),
            label_paths=np.asarray(label_paths),
            labels=label_sequence,
            label_available=label_available,
            ed_frame_index0=np.asarray(frame_index0_from_info(acdc_info, "ED"), dtype=np.int32),
            es_frame_index0=np.asarray(frame_index0_from_info(acdc_info, "ES"), dtype=np.int32),
        )
        print("Saved %s shape=%s roi=%s:%s source=%s" % (
            output_path, sequence.shape, roi_start.tolist(), roi_stop.tolist(), used_roi_source))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="./preprocessed_sequences")
    parser.add_argument("--single_file", type=str, default=None)
    parser.add_argument("--acdc_patterns", type=str, nargs="+",
                        default=[
                            "/Volumes/Transcend/ACDC/database/testing/patient*/patient*_4d.nii.gz",
                            "/Volumes/Transcend/ACDC/database/training/patient*/patient*_4d.nii.gz",
                        ])
    parser.add_argument("--preview_dir", type=str, default=None)
    parser.add_argument("--preview_frames", type=int, default=4)
    parser.add_argument("--roi_source", type=str, default="labels", choices=["labels", "foreground"])
    parser.add_argument("--roi_labels", type=int, nargs="+", default=[1, 2, 3],
                        help="ACDC labels used for ROI: RV=1, MYO=2, LV=3.")
    parser.add_argument("--label_paths", type=str, nargs="+", default=None,
                        help="Optional explicit label NIfTI paths. Defaults to patient*_frame*_gt.nii.gz next to the 4D file.")
    parser.add_argument("--time_axis", type=int, default=-1)
    parser.add_argument("--roi_margin", type=int, default=8)
    parser.add_argument("--foreground_threshold", type=float, default=0.0)
    parser.add_argument("--target_xy_spacing", type=float, nargs=2, default=None,
                        help="Optional in-plane resampling before ROI crop, e.g. --target_xy_spacing 1.8 1.8 for the ACDC paper protocol.")
    parser.add_argument("--max_frames", type=int, default=None)
    parser.add_argument("--max_patients", type=int, default=None)
    main(parser.parse_args())
