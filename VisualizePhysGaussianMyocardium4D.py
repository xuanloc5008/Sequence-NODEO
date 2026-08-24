#!/usr/bin/env python3
"""Create matched before/after MYO-on-MRI GIFs for PhysGaussian correction."""

import argparse
import os

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np

from ReconstructMyocardiumPhysGaussian import load_reconstruction_inputs
from VisualizePointCloud4D import _gray_rgb, _intensity_limits, extract_slice
from VisualizeRegistrationGIF import LABEL_COLORS, overlay_label


def load_physgaussian_visualization_data(
        sequence_npz, result_dir, reconstruction_dir, myo_label=2):
    inputs = load_reconstruction_inputs(
        sequence_npz, result_dir, myo_label=myo_label
    )
    with np.load(sequence_npz, allow_pickle=False) as data:
        sequence = np.asarray(data["sequence"], dtype=np.float32)
        patient_id = str(data["patient_id"].item()) if "patient_id" in data else "unknown"
        es_frame = int(data["es_frame_index0"].item()) if "es_frame_index0" in data else None
    selected = np.asarray(inputs["selected_indices"], dtype=np.int32)
    if np.any(selected < 0) or np.any(selected >= sequence.shape[0]):
        raise ValueError("selected_frame_indices contains an invalid MRI frame")
    mri = sequence[selected]
    before_myo = inputs["frame_labels"] == int(myo_label)

    corrected_path = os.path.join(
        reconstruction_dir, "corrected_myo_sequence.nii.gz"
    )
    if not os.path.isfile(corrected_path):
        raise FileNotFoundError(corrected_path)
    after_myo = np.asarray(nib.load(corrected_path).get_fdata() > 0.5, dtype=bool)
    expected_shape = mri.shape
    if before_myo.shape != expected_shape or after_myo.shape != expected_shape:
        raise ValueError(
            "Expected MRI and MYO sequences to share shape %s; before=%s after=%s"
            % (expected_shape, before_myo.shape, after_myo.shape)
        )
    return {
        "mri": mri,
        "before_myo": before_myo,
        "after_myo": after_myo,
        "selected_indices": selected,
        "ed_local_index": int(inputs["ed_local_index"]),
        "ed_frame": int(selected[int(inputs["ed_local_index"])]),
        "es_frame": es_frame,
        "patient_id": patient_id,
        "voxel_spacing": np.asarray(inputs["voxel_spacing"], dtype=np.float32),
    }


def resolve_myo_slice(data, slice_axis="z", slice_index=None):
    axis_by_name = {"x": 0, "y": 1, "z": 2}
    axis = axis_by_name[slice_axis]
    spatial_shape = data["mri"].shape[1:]
    if len(spatial_shape) != 3:
        raise ValueError("PhysGaussian MYO visualization requires a 3D+t sequence")
    if slice_index is None:
        ed_mask = data["before_myo"][data["ed_local_index"]]
        reduce_axes = tuple(index for index in range(3) if index != axis)
        area = np.sum(ed_mask, axis=reduce_axes)
        if not np.any(area):
            combined = np.logical_or(data["before_myo"], data["after_myo"])
            reduce_axes_4d = (0,) + tuple(index + 1 for index in reduce_axes)
            area = np.sum(combined, axis=reduce_axes_4d)
        slice_index = int(np.argmax(area)) if np.any(area) else spatial_shape[axis] // 2
    if slice_index < 0 or slice_index >= spatial_shape[axis]:
        raise ValueError(
            "slice_index %d is outside [0, %d) for axis %s"
            % (slice_index, spatial_shape[axis], slice_axis)
        )
    return axis, int(slice_index)


def render_myo_overlay_frame(
        mri,
        myo,
        low,
        high,
        patient_id,
        stage_name,
        local_index,
        original_index,
        phase,
        slice_axis,
        slice_index,
        overlay_alpha=0.45):
    rgb = _gray_rgb(mri, low, high)
    label = np.where(myo, 2, 0).astype(np.int16)
    overlay = overlay_label(rgb, label, alpha=overlay_alpha, contour_only=False)
    figure, axis = plt.subplots(figsize=(6.2, 6.2), dpi=110)
    axis.imshow(overlay, origin="lower")
    if np.any(myo):
        axis.contour(
            myo.astype(np.float32),
            levels=[0.5],
            colors=[np.asarray(LABEL_COLORS[2]) / 255.0],
            linewidths=1.2,
            origin="lower",
        )
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title("%s\nMYO %s" % (patient_id, stage_name), fontsize=13)
    phase_text = " | %s" % phase if phase else ""
    axis.set_xlabel(
        "time %d | original frame %d%s | %s=%d"
        % (local_index, original_index, phase_text, slice_axis, slice_index),
        fontsize=10,
    )
    figure.legend(
        handles=[Patch(
            facecolor=np.asarray(LABEL_COLORS[2]) / 255.0,
            label="MYO label",
        )],
        loc="lower center",
        frameon=False,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.canvas.draw()
    rgba = np.asarray(figure.canvas.buffer_rgba()).copy()
    plt.close(figure)
    return rgba[:, :, :3]


def _phase_name(original_index, ed_frame, es_frame):
    phases = []
    if original_index == ed_frame:
        phases.append("ED")
    if es_frame is not None and original_index == es_frame:
        phases.append("ES")
    return "/".join(phases)


def save_physgaussian_before_after_gifs(
        sequence_npz,
        result_dir,
        reconstruction_dir,
        before_output=None,
        after_output=None,
        slice_axis="z",
        slice_index=None,
        duration=0.35,
        overlay_alpha=0.45,
        myo_label=2):
    data = load_physgaussian_visualization_data(
        sequence_npz,
        result_dir,
        reconstruction_dir,
        myo_label=myo_label,
    )
    axis, resolved_slice = resolve_myo_slice(
        data, slice_axis=slice_axis, slice_index=slice_index
    )
    low, high = _intensity_limits(data["mri"], data["mri"])
    before_frames = []
    after_frames = []
    for local_index, original_index in enumerate(data["selected_indices"]):
        image_slice = extract_slice(data["mri"][local_index], axis, resolved_slice)
        phase = _phase_name(
            int(original_index), data["ed_frame"], data["es_frame"]
        )
        common = dict(
            mri=image_slice,
            low=low,
            high=high,
            patient_id=data["patient_id"],
            local_index=local_index,
            original_index=int(original_index),
            phase=phase,
            slice_axis=slice_axis,
            slice_index=resolved_slice,
            overlay_alpha=overlay_alpha,
        )
        before_frames.append(render_myo_overlay_frame(
            myo=extract_slice(
                data["before_myo"][local_index], axis, resolved_slice
            ),
            stage_name="before PhysGaussian reconstruction",
            **common,
        ))
        after_frames.append(render_myo_overlay_frame(
            myo=extract_slice(
                data["after_myo"][local_index], axis, resolved_slice
            ),
            stage_name="after PhysGaussian reconstruction",
            **common,
        ))

    before_output = before_output or os.path.join(
        reconstruction_dir, "myo_before_reconstruction.gif"
    )
    after_output = after_output or os.path.join(
        reconstruction_dir, "myo_after_reconstruction.gif"
    )
    for output, frames in (
            (before_output, before_frames), (after_output, after_frames)):
        os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
        imageio.mimsave(output, frames, duration=duration, loop=0)
    return {
        "before_output": before_output,
        "after_output": after_output,
        "frame_count": len(before_frames),
        "slice_axis": slice_axis,
        "slice_index": resolved_slice,
    }


def main(config):
    summary = save_physgaussian_before_after_gifs(
        sequence_npz=config.sequence_npz,
        result_dir=config.result_dir,
        reconstruction_dir=config.reconstruction_dir,
        before_output=config.before_output,
        after_output=config.after_output,
        slice_axis=config.slice_axis,
        slice_index=config.slice_index,
        duration=config.duration,
        overlay_alpha=config.overlay_alpha,
        myo_label=config.myo_label,
    )
    print("Before reconstruction GIF:", summary["before_output"])
    print("After reconstruction GIF:", summary["after_output"])
    print("Frames:", summary["frame_count"])
    print("Slice: %s=%d" % (summary["slice_axis"], summary["slice_index"]))


def build_parser():
    parser = argparse.ArgumentParser(
        description="Visualize MYO before and after PhysGaussian reconstruction"
    )
    parser.add_argument("--sequence_npz", required=True)
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--reconstruction_dir", required=True)
    parser.add_argument("--before_output", default=None)
    parser.add_argument("--after_output", default=None)
    parser.add_argument("--slice_axis", choices=["x", "y", "z"], default="z")
    parser.add_argument("--slice_index", type=int, default=None)
    parser.add_argument("--duration", type=float, default=0.35)
    parser.add_argument("--overlay_alpha", type=float, default=0.45)
    parser.add_argument("--myo_label", type=int, default=2)
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
