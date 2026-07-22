import argparse
import glob
import os

import nibabel as nib
import numpy as np


FONT = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01111", "10000", "10000", "10111", "10001", "10001", "01111"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "X": ["10001", "01010", "00100", "00100", "00100", "01010", "10001"],
    " ": ["000", "000", "000", "000", "000", "000", "000"],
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


def make_frame(source_slice, predicted_slice, fixed_slice, gap=6):
    source, predicted, fixed = scale_to_uint8_stack([source_slice, predicted_slice, fixed_slice])
    tiles = [
        add_label(source, "SOURCE"),
        add_label(predicted, "PREDICTED"),
        add_label(fixed, "FIXED"),
    ]
    height = max(tile.shape[0] for tile in tiles)
    width = sum(tile.shape[1] for tile in tiles) + gap * (len(tiles) - 1)
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    x = 0
    for tile in tiles:
        frame[:tile.shape[0], x:x + tile.shape[1]] = tile
        x += tile.shape[1] + gap
    return frame


def load_warped_frames(result_dir):
    paths = sorted(glob.glob(os.path.join(result_dir, "warped_t*.nii.gz")))
    if len(paths) == 0:
        raise FileNotFoundError("No warped_t*.nii.gz files found in %s" % result_dir)
    return [nib.load(path).get_fdata().astype(np.float32) for path in paths]


def save_registration_gif(sequence_npz, result_dir, output, slice_index=None, duration=0.35, frame_indices=None):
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

    source = selected[0, :, :, slice_index]
    gif_frames = []
    for idx, warped in enumerate(warped_frames, start=1):
        fixed = selected[idx, :, :, slice_index]
        predicted = warped[:, :, slice_index]
        gif_frames.append(make_frame(source, predicted, fixed))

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
    )
    print("Saved GIF:", output)
    print("frames:", num_frames)
    print("z slice:", slice_index)
    print("columns: SOURCE frame, PREDICTED warped, FIXED frame")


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
    main(parser.parse_args())
