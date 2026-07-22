import argparse
import os
import struct
import zlib

import numpy as np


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
    if image.ndim != 2:
        raise ValueError("Expected grayscale image, got %s" % (image.shape,))

    raw = b"".join(b"\x00" + image[i].tobytes() for i in range(image.shape[0]))
    height, width = image.shape

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9))
    png += chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def make_montage(sequence, max_frames=12, slice_index=None, columns=4, gap=6):
    if sequence.ndim != 4:
        raise ValueError("Expected sequence shape [T, X, Y, Z], got %s" % (sequence.shape,))

    num_frames, x, y, z = sequence.shape
    frame_ids = np.linspace(0, num_frames - 1, min(max_frames, num_frames)).round().astype(int)
    if slice_index is None:
        slice_index = z // 2

    tiles = [scale_to_uint8(sequence[i, :, :, slice_index]) for i in frame_ids]
    rows = int(np.ceil(len(tiles) / float(columns)))
    montage_h = rows * x + (rows - 1) * gap
    montage_w = columns * y + (columns - 1) * gap
    montage = np.zeros((montage_h, montage_w), dtype=np.uint8)

    for tile_idx, tile in enumerate(tiles):
        row = tile_idx // columns
        col = tile_idx % columns
        y0 = row * (x + gap)
        x0 = col * (y + gap)
        montage[y0:y0 + x, x0:x0 + y] = tile
    return montage, frame_ids, slice_index


def main(config):
    data = np.load(config.sequence_npz, allow_pickle=False)
    sequence = data["sequence"].astype(np.float32)
    montage, frame_ids, slice_index = make_montage(
        sequence,
        max_frames=config.max_frames,
        slice_index=config.slice_index,
        columns=config.columns,
        gap=config.gap,
    )

    output_path = config.output
    if output_path is None:
        base = os.path.basename(config.sequence_npz).replace(".npz", "_cropped_frames.png")
        output_path = os.path.join(os.path.dirname(config.sequence_npz), base)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    write_png(output_path, montage)

    patient_id = str(data["patient_id"]) if "patient_id" in data else "unknown"
    roi_start = data["roi_start"].tolist() if "roi_start" in data else None
    roi_stop = data["roi_stop"].tolist() if "roi_stop" in data else None
    print("Saved montage:", output_path)
    print("patient_id:", patient_id)
    print("sequence shape [T, X, Y, Z]:", sequence.shape)
    print("shown frames:", frame_ids.tolist())
    print("shown z slice:", slice_index)
    print("roi:", roi_start, roi_stop)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_npz", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--max_frames", type=int, default=12)
    parser.add_argument("--slice_index", type=int, default=None)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--gap", type=int, default=6)
    main(parser.parse_args())
