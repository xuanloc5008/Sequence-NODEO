import argparse
import glob
import os

import nibabel as nib
import numpy as np
from scipy import ndimage


FONT = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01111", "10000", "10000", "10111", "10001", "10001", "01111"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "X": ["10001", "01010", "00100", "00100", "00100", "01010", "10001"],
    " ": ["000", "000", "000", "000", "000", "000", "000"],
}

LABEL_COLORS = {
    1: (255, 64, 64),
    2: (64, 220, 96),
    3: (64, 144, 255),
}


def scale_to_uint8_stack(images):
    values = np.concatenate([img[np.isfinite(img)].reshape(-1) for img in images])
    if values.size == 0:
        return [np.zeros(img.shape, dtype=np.uint8) for img in images]
    lo, hi = np.percentile(values, [1, 99])
    if hi <= lo:
        hi = lo + 1.0
    scaled = []
    for image in images:
        image = np.clip((image.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
        scaled.append((image * 255).astype(np.uint8))
    return scaled


def draw_text(rgb, text, row=6, col=6, scale=2, color=(255, 255, 255)):
    x = col
    for ch in text.upper():
        glyph = FONT.get(ch, FONT[" "])
        for gy, line in enumerate(glyph):
            for gx, bit in enumerate(line):
                if bit == "1":
                    y0 = row + gy * scale
                    x0 = x + gx * scale
                    rgb[y0:y0 + scale, x0:x0 + scale] = color
        x += (len(glyph[0]) + 1) * scale
    return rgb


def add_label(tile, label):
    rgb = np.stack([tile] * 3, axis=-1)
    bar_h = 24
    out = np.zeros((rgb.shape[0] + bar_h, rgb.shape[1], 3), dtype=np.uint8)
    out[:bar_h] = 20
    out[bar_h:] = rgb
    return draw_text(out, label, row=5, col=6, scale=2)


def overlay_label(rgb, label_slice, alpha=0.45, label_colors=None, contour_only=False):
    if label_slice is None:
        return rgb
    label_colors = LABEL_COLORS if label_colors is None else label_colors
    label_slice = np.asarray(label_slice)
    out = rgb.astype(np.float32).copy()
    for label, color in label_colors.items():
        mask = label_slice == label
        if contour_only and np.any(mask):
            inner = mask.copy()
            inner[1:-1, 1:-1] = (
                mask[1:-1, 1:-1]
                & mask[:-2, 1:-1]
                & mask[2:, 1:-1]
                & mask[1:-1, :-2]
                & mask[1:-1, 2:]
            )
            mask = mask & ~inner
        if np.any(mask):
            color_arr = np.asarray(color, dtype=np.float32)
            out[mask] = (1.0 - alpha) * out[mask] + alpha * color_arr
    return np.clip(out, 0, 255).astype(np.uint8)


def smooth_discrete_label(label_slice, sigma=0.8, label_colors=None):
    if label_slice is None or sigma is None or sigma <= 0:
        return label_slice
    label_colors = LABEL_COLORS if label_colors is None else label_colors
    label_values = np.asarray([0] + sorted(label_colors.keys()), dtype=np.int16)
    label_slice = np.asarray(label_slice)
    scores = []
    for label in label_values:
        scores.append(ndimage.gaussian_filter((label_slice == label).astype(np.float32), sigma=sigma, mode="nearest"))
    scores = np.stack(scores, axis=0)
    return label_values[np.argmax(scores, axis=0)].astype(np.int16)


def colorize_label(label_slice, shape, label_colors=None):
    label_colors = LABEL_COLORS if label_colors is None else label_colors
    out = np.zeros((shape[0], shape[1], 3), dtype=np.uint8)
    if label_slice is None:
        return out
    label_slice = np.asarray(label_slice)
    for label, color in label_colors.items():
        out[label_slice == label] = color
    return out


def add_label_rgb(rgb, label):
    bar_h = 24
    out = np.zeros((rgb.shape[0] + bar_h, rgb.shape[1], 3), dtype=np.uint8)
    out[:bar_h] = 20
    out[bar_h:] = rgb
    return draw_text(out, label, row=5, col=6, scale=2)


def make_frame(source_slice, predicted_slice, fixed_slice, gap=6,
               source_label_slice=None, predicted_label_slice=None, fixed_label_slice=None,
               overlay_labels=False, overlay_alpha=0.45, contour_only=False,
               show_label_masks=False, smooth_predicted_labels=False,
               predicted_label_smoothing_sigma=0.8):
    source, predicted, fixed = scale_to_uint8_stack([source_slice, predicted_slice, fixed_slice])
    if smooth_predicted_labels:
        predicted_label_slice = smooth_discrete_label(predicted_label_slice, sigma=predicted_label_smoothing_sigma)
    if overlay_labels:
        source_rgb = overlay_label(np.stack([source] * 3, axis=-1), source_label_slice, alpha=overlay_alpha, contour_only=contour_only)
        predicted_rgb = overlay_label(np.stack([predicted] * 3, axis=-1), predicted_label_slice, alpha=overlay_alpha, contour_only=contour_only)
        fixed_rgb = overlay_label(np.stack([fixed] * 3, axis=-1), fixed_label_slice, alpha=overlay_alpha, contour_only=contour_only)
        tiles = [
            add_label_rgb(source_rgb, "SOURCE"),
            add_label_rgb(predicted_rgb, "PREDICTED"),
            add_label_rgb(fixed_rgb, "FIXED"),
        ]
    else:
        tiles = [
            add_label(source, "SOURCE"),
            add_label(predicted, "PREDICTED"),
            add_label(fixed, "FIXED"),
        ]

    rows = [tiles]
    if show_label_masks:
        mask_tiles = [
            add_label_rgb(colorize_label(source_label_slice, source.shape), "SOURCE MASK"),
            add_label_rgb(colorize_label(predicted_label_slice, predicted.shape), "PREDICTED MASK"),
            add_label_rgb(colorize_label(fixed_label_slice, fixed.shape), "FIXED MASK"),
        ]
        rows.append(mask_tiles)

    row_images = []
    for row_tiles in rows:
        height = max(tile.shape[0] for tile in row_tiles)
        width = sum(tile.shape[1] for tile in row_tiles) + gap * (len(row_tiles) - 1)
        row = np.zeros((height, width, 3), dtype=np.uint8)
        x = 0
        for tile in row_tiles:
            row[:tile.shape[0], x:x + tile.shape[1]] = tile
            x += tile.shape[1] + gap
        row_images.append(row)

    width = max(row.shape[1] for row in row_images)
    height = sum(row.shape[0] for row in row_images) + gap * (len(row_images) - 1)
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    y = 0
    for row in row_images:
        frame[y:y + row.shape[0], :row.shape[1]] = row
        y += row.shape[0] + gap
    return frame


def load_warped_frames(result_dir):
    paths = sorted(glob.glob(os.path.join(result_dir, "warped_t*.nii.gz")))
    if len(paths) == 0:
        raise FileNotFoundError("No warped_t*.nii.gz files found in %s" % result_dir)
    return [nib.load(path).get_fdata().astype(np.float32) for path in paths]


def load_warped_labels(result_dir):
    path = os.path.join(result_dir, "warped_labels_sequence.nii.gz")
    if not os.path.exists(path):
        return None
    labels = nib.load(path).get_fdata().astype(np.int16)
    if labels.ndim != 4:
        raise ValueError("Expected warped label sequence shape [T-1, X, Y, Z], got %s from %s" % (labels.shape, path))
    return labels


def load_label_data(data):
    if "labels" not in data:
        return None, None
    labels = data["labels"].astype(np.int16)
    label_available = data["label_available"].astype(bool) if "label_available" in data else np.ones(labels.shape[0], dtype=bool)
    return labels, label_available


def save_registration_gif(sequence_npz, result_dir, output, slice_index=None, duration=0.35, frame_indices=None,
                          overlay_labels=False, overlay_alpha=0.45, contour_only=False,
                          show_label_masks=False, smooth_predicted_labels=False,
                          predicted_label_smoothing_sigma=0.8, include_source_frame=False,
                          fixed_overlay_predicted_labels=False):
    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise ImportError("Please install imageio to write GIF files: pip install imageio") from exc

    data = np.load(sequence_npz, allow_pickle=False)
    sequence = data["sequence"].astype(np.float32)
    if sequence.ndim != 4:
        raise ValueError("Expected sequence shape [T, X, Y, Z], got %s" % (sequence.shape,))

    if frame_indices is None:
        frame_indices = np.arange(sequence.shape[0])
    else:
        frame_indices = np.asarray(frame_indices, dtype=np.int32)
    if frame_indices.size < 2:
        raise ValueError("frame_indices must include one source and at least one fixed frame")
    if np.any(frame_indices < 0) or np.any(frame_indices >= sequence.shape[0]):
        raise ValueError("frame_indices %s out of range for sequence with %d frames" % (frame_indices.tolist(), sequence.shape[0]))

    selected = sequence[frame_indices]
    warped_frames = load_warped_frames(result_dir)
    if len(warped_frames) != selected.shape[0] - 1:
        raise ValueError("Expected %d warped frames, found %d in %s" % (selected.shape[0] - 1, len(warped_frames), result_dir))

    if slice_index is None:
        slice_index = selected.shape[3] // 2

    label_requested = overlay_labels or show_label_masks
    labels, label_available = load_label_data(data)
    warped_labels = load_warped_labels(result_dir) if label_requested else None
    if label_requested and labels is None:
        print("Warning: label visualization requested, but sequence_npz has no labels; writing image-only GIF.")
        overlay_labels = False
        show_label_masks = False
    if label_requested and warped_labels is None:
        print("Warning: label visualization requested, but warped_labels_sequence.nii.gz was not found; predicted column has no propagated label.")

    source = selected[0, :, :, slice_index]
    source_label = None
    if label_requested and labels is not None and label_available[frame_indices[0]]:
        source_label = labels[frame_indices[0], :, :, slice_index]
    gif_frames = []
    if include_source_frame:
        gif_frames.append(make_frame(
            source,
            source,
            source,
            source_label_slice=source_label,
            predicted_label_slice=source_label,
            fixed_label_slice=source_label,
            overlay_labels=overlay_labels,
            overlay_alpha=overlay_alpha,
            contour_only=contour_only,
            show_label_masks=show_label_masks,
            smooth_predicted_labels=False,
            predicted_label_smoothing_sigma=predicted_label_smoothing_sigma,
        ))
    for idx, warped in enumerate(warped_frames, start=1):
        fixed = selected[idx, :, :, slice_index]
        predicted = warped[:, :, slice_index]
        fixed_label = None
        predicted_label = None
        if label_requested and labels is not None and label_available[frame_indices[idx]]:
            fixed_label = labels[frame_indices[idx], :, :, slice_index]
        if label_requested and warped_labels is not None:
            predicted_label = warped_labels[idx - 1, :, :, slice_index]
        if fixed_overlay_predicted_labels and predicted_label is not None and fixed_label is None:
            fixed_label = predicted_label
        gif_frames.append(make_frame(
            source,
            predicted,
            fixed,
            source_label_slice=source_label,
            predicted_label_slice=predicted_label,
            fixed_label_slice=fixed_label,
            overlay_labels=overlay_labels,
            overlay_alpha=overlay_alpha,
            contour_only=contour_only,
            show_label_masks=show_label_masks,
            smooth_predicted_labels=smooth_predicted_labels,
            predicted_label_smoothing_sigma=predicted_label_smoothing_sigma,
        ))

    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    imageio.mimsave(output, gif_frames, duration=duration)
    return output, len(gif_frames), slice_index


def main(config):
    frame_indices = config.frame_indices
    if frame_indices is None and config.frame_indices_file is not None:
        frame_indices = np.loadtxt(config.frame_indices_file, dtype=np.int32).reshape(-1)
    output, num_frames, slice_index = save_registration_gif(
        sequence_npz=config.sequence_npz,
        result_dir=config.result_dir,
        output=config.output,
        slice_index=config.slice_index,
        duration=config.duration,
        frame_indices=frame_indices,
        overlay_labels=config.overlay_labels,
        overlay_alpha=config.overlay_alpha,
        contour_only=config.label_contours,
        show_label_masks=config.show_label_masks,
        smooth_predicted_labels=config.smooth_predicted_labels,
        predicted_label_smoothing_sigma=config.predicted_label_smoothing_sigma,
        include_source_frame=config.include_source_frame,
        fixed_overlay_predicted_labels=config.fixed_overlay_predicted_labels,
    )
    print("Saved GIF:", output)
    print("frames:", num_frames)
    print("z slice:", slice_index)
    print("columns: SOURCE frame, PREDICTED warped, FIXED frame")
    if config.overlay_labels:
        print("label colors: RV=red, MYO=green, LV=blue")
    if config.show_label_masks:
        print("extra row: SOURCE MASK, PREDICTED MASK, FIXED MASK")
    if config.smooth_predicted_labels:
        print("predicted label smoothing sigma:", config.predicted_label_smoothing_sigma)
    if config.include_source_frame:
        print("first frame: SOURCE = PREDICTED = FIXED identity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_npz", type=str, required=True)
    parser.add_argument("--result_dir", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--slice_index", type=int, default=None)
    parser.add_argument("--duration", type=float, default=0.35)
    parser.add_argument("--frame_indices", type=int, nargs="+", default=None,
                        help="Original sequence indices used for visualization. First index is source.")
    parser.add_argument("--frame_indices_file", type=str, default=None,
                        help="Text file saved by SequentialRegistration.py with selected original frame indices.")
    parser.add_argument("--overlay_labels", action="store_true")
    parser.add_argument("--overlay_alpha", type=float, default=0.45)
    parser.add_argument("--label_contours", action="store_true")
    parser.add_argument("--show_label_masks", action="store_true")
    parser.add_argument("--smooth_predicted_labels", action="store_true")
    parser.add_argument("--predicted_label_smoothing_sigma", type=float, default=0.8)
    parser.add_argument("--include_source_frame", action="store_true")
    parser.add_argument("--fixed_overlay_predicted_labels", action="store_true",
                        help="When fixed GT is unavailable, draw the predicted propagated label on the FIXED image column.")
    main(parser.parse_args())
