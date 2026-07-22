import argparse
import glob
import os

import nibabel as nib
import numpy as np


def normalize_for_display(image, lo=None, hi=None):
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return np.zeros_like(image, dtype=np.float32), 0.0, 1.0
    if lo is None or hi is None:
        lo, hi = np.percentile(finite, [1, 99])
        if hi <= lo:
            hi = lo + 1.0
    image = np.clip((image.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
    return image, lo, hi


def load_warped_frames(result_dir):
    paths = sorted(glob.glob(os.path.join(result_dir, "warped_t*.nii.gz")))
    if len(paths) == 0:
        raise FileNotFoundError("No warped_t*.nii.gz files found in %s" % result_dir)
    return [nib.load(path).get_fdata().astype(np.float32) for path in paths]


def load_frame_indices(result_dir, frame_indices_file=None, frame_indices=None):
    if frame_indices is not None:
        return np.asarray(frame_indices, dtype=np.int32)
    if frame_indices_file is None:
        frame_indices_file = os.path.join(result_dir, "selected_frame_indices.txt")
    if os.path.exists(frame_indices_file):
        return np.loadtxt(frame_indices_file, dtype=np.int32).reshape(-1)
    return None


def make_panel(sequence, warped, source_index, target_index, slice_index, output, dataset_name="ACDC"):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Please install matplotlib to write panel PNG files: pip install matplotlib") from exc

    source_slice = sequence[source_index, :, :, slice_index]
    target_slice = sequence[target_index, :, :, slice_index]
    predicted_slice = warped[:, :, slice_index]
    diff_slice = np.abs(predicted_slice - target_slice)

    stacked = np.concatenate([
        source_slice[np.isfinite(source_slice)].reshape(-1),
        target_slice[np.isfinite(target_slice)].reshape(-1),
        predicted_slice[np.isfinite(predicted_slice)].reshape(-1),
    ])
    lo, hi = np.percentile(stacked, [1, 99])
    if hi <= lo:
        hi = lo + 1.0

    source_disp, _, _ = normalize_for_display(source_slice, lo, hi)
    predicted_disp, _, _ = normalize_for_display(predicted_slice, lo, hi)
    target_disp, _, _ = normalize_for_display(target_slice, lo, hi)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.8), constrained_layout=True)
    fig.suptitle("%s | raw time=%d | slice=%d" % (dataset_name, target_index, slice_index), fontsize=15)

    panels = [
        ("Fixed I0", source_disp, "gray"),
        ("NODEO predicted", predicted_disp, "gray"),
        ("Target", target_disp, "gray"),
        ("|Predicted - Target|", diff_slice, "magma"),
    ]

    for ax, (title, image, cmap) in zip(axes, panels):
        ax.imshow(np.rot90(image), cmap=cmap)
        ax.set_title(title, fontsize=14)
        ax.axis("off")

    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_registration_panels(sequence_npz, result_dir, output_dir, slice_index=None,
                             frame_indices_file=None, frame_indices=None, max_panels=None,
                             dataset_name="ACDC"):
    data = np.load(sequence_npz, allow_pickle=False)
    sequence = data["sequence"].astype(np.float32)
    if sequence.ndim != 4:
        raise ValueError("Expected sequence shape [T, X, Y, Z], got %s" % (sequence.shape,))

    selected_indices = load_frame_indices(result_dir, frame_indices_file=frame_indices_file, frame_indices=frame_indices)
    if selected_indices is None:
        selected_indices = np.arange(sequence.shape[0])
    if selected_indices.size < 2:
        raise ValueError("Need source plus at least one target frame for panel visualization")

    warped_frames = load_warped_frames(result_dir)
    if len(warped_frames) != selected_indices.size - 1:
        raise ValueError("Expected %d warped frames, found %d in %s" % (
            selected_indices.size - 1, len(warped_frames), result_dir))

    if slice_index is None:
        slice_index = sequence.shape[3] // 2

    source_index = int(selected_indices[0])
    target_indices = selected_indices[1:]
    if max_panels is not None:
        target_indices = target_indices[:max_panels]
        warped_frames = warped_frames[:max_panels]

    os.makedirs(output_dir, exist_ok=True)
    outputs = []
    for step_idx, (target_index, warped) in enumerate(zip(target_indices, warped_frames), start=1):
        output = os.path.join(output_dir, "panel_t%03d_raw%03d.png" % (step_idx, int(target_index)))
        make_panel(
            sequence=sequence,
            warped=warped,
            source_index=source_index,
            target_index=int(target_index),
            slice_index=slice_index,
            output=output,
            dataset_name=dataset_name,
        )
        outputs.append(output)
    return outputs


def main(config):
    outputs = save_registration_panels(
        sequence_npz=config.sequence_npz,
        result_dir=config.result_dir,
        output_dir=config.output_dir,
        slice_index=config.slice_index,
        frame_indices_file=config.frame_indices_file,
        frame_indices=config.frame_indices,
        max_panels=config.max_panels,
        dataset_name=config.dataset_name,
    )
    print("Saved %d panel PNG files to %s" % (len(outputs), config.output_dir))
    for output in outputs:
        print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_npz", type=str, required=True)
    parser.add_argument("--result_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--slice_index", type=int, default=None)
    parser.add_argument("--frame_indices_file", type=str, default=None)
    parser.add_argument("--frame_indices", type=int, nargs="+", default=None)
    parser.add_argument("--max_panels", type=int, default=None)
    parser.add_argument("--dataset_name", type=str, default="ACDC")
    main(parser.parse_args())
