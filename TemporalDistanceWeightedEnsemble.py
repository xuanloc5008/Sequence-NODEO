"""Temporal Distance-Weighted Ensemble for 4D Cardiac Label Propagation.

This module implements a temporal distance-weighted ensemble that blends
label probability maps from forward (ED->ES) and backward (ES->ED) PointODE registrations
based on their temporal distance to the anchor frames (ED and ES).

Formula
-------
For a frame t between two anchors t_A and t_B (with t_A < t_B):
    d_A = t - t_A
    d_B = t_B - t
    w_A = d_B / (d_A + d_B)
    w_B = d_A / (d_A + d_B)

    P_ensemble(c, x, y, z, t) = w_A * P_A(c, x, y, z, t) + w_B * P_B(c, x, y, z, t)
    Label_raw(x, y, z, t) = argmax_c P_ensemble(c, x, y, z, t)

Usage
-----
    python TemporalDistanceWeightedEnsemble.py \\
        --sequence_npz   /path/patient105_sequence.npz \\
        --ed_to_es_dir   /path/results/ed_to_es/patient105 \\
        --es_to_ed_dir   /path/results/es_to_ed/patient105 \\
        --stitching_nii  /path/results/bidirectional_merged/patient105/final_labels_sequence.nii.gz \\
        --output_dir     /path/results/ensemble_test
"""

from __future__ import annotations

import argparse
import csv
import os
import time

import imageio
import nibabel as nib
import numpy as np
from scipy import ndimage

from MergeBidirectionalPointCloudResults import (
    _intensity_limits,
    _validate_direction,
    cyclic_interval,
    extract_slice,
    load_direction_result,
    load_preprocessed_sequence,
    render_comparison_frame,
    resolve_slice_index,
)
from SectorCorrectNODEOLabels import correct_label_sequence
from TopologyConstrainedGaussianSplatting import correct_gaussian_sequence
from Utils import save_nii


# ──────────────────────────────────────────────────────────────────────────────
# One-hot / Soft probability conversion
# ──────────────────────────────────────────────────────────────────────────────

def label_to_one_hot(label_vol: np.ndarray, num_classes: int = 4) -> np.ndarray:
    """Convert integer label volume (X,Y,Z) to one-hot probability map (C,X,Y,Z)."""
    C = num_classes
    spatial_shape = label_vol.shape
    one_hot = np.zeros((C,) + spatial_shape, dtype=np.float32)
    for c in range(C):
        one_hot[c] = (label_vol == c).astype(np.float32)
    return one_hot


def label_to_distance_probability(label_vol: np.ndarray, num_classes: int = 4, sigma: float = 1.5) -> np.ndarray:
    """Convert integer label volume to soft distance-transform probabilities."""
    C = num_classes
    spatial_shape = label_vol.shape
    probs = np.zeros((C,) + spatial_shape, dtype=np.float32)

    for c in range(1, C):
        mask = (label_vol == c)
        if np.any(mask):
            dist_inside = ndimage.distance_transform_edt(mask)
            dist_outside = ndimage.distance_transform_edt(~mask)
            sdf = dist_inside - dist_outside
            probs[c] = 1.0 / (1.0 + np.exp(-sdf / sigma))
        else:
            probs[c] = 0.0

    # Background probability is remainder
    fg_sum = probs[1:].sum(axis=0)
    probs[0] = np.maximum(1.0 - fg_sum, 0.0)

    # Normalize across classes
    total = probs.sum(axis=0, keepdims=True)
    total[total < 1e-6] = 1.0
    return probs / total


# ──────────────────────────────────────────────────────────────────────────────
# Core Temporal Ensemble Logic
# ──────────────────────────────────────────────────────────────────────────────

def compute_temporal_weights(
        frame_index: int,
        ed_index: int,
        es_index: int,
        frame_count: int) -> tuple[float, float, str]:
    """Compute temporal distance weights w_ED and w_ES for frame_index.

    Returns
    -------
    (w_ED, w_ES, interval_name)
    """
    if frame_index == ed_index:
        return 1.0, 0.0, "anchor_ed"
    if frame_index == es_index:
        return 0.0, 1.0, "anchor_es"

    # Forward arc: ED -> ES
    ed_interval = cyclic_interval(ed_index, es_index, frame_count)
    if frame_index in ed_interval:
        d_ed = float(frame_index - ed_index if frame_index >= ed_index else frame_index + frame_count - ed_index)
        d_es = float(es_index - frame_index if es_index >= frame_index else es_index + frame_count - frame_index)
        total = d_ed + d_es
        w_ed = d_es / total
        w_es = d_ed / total
        return w_ed, w_es, "ED_to_ES_arc"

    # Backward arc: ES -> ED
    es_interval = cyclic_interval(es_index, ed_index, frame_count)
    if frame_index in es_interval:
        d_es = float(frame_index - es_index if frame_index >= es_index else frame_index + frame_count - es_index)
        d_ed = float(ed_index - frame_index if ed_index >= frame_index else ed_index + frame_count - frame_index)
        total = d_ed + d_es
        w_es = d_ed / total
        w_ed = d_es / total
        return w_ed, w_es, "ES_to_ED_arc"

    return 0.5, 0.5, "unknown"


def run_temporal_distance_weighted_ensemble(
        sequence_npz: str,
        ed_to_es_dir: str,
        es_to_ed_dir: str,
        output_dir: str,
        stitching_nii: str | None = None,
        num_classes: int = 4) -> dict:
    """Run Temporal Distance-Weighted Ensemble + Correction + Gif Rendering.

    Returns
    -------
    dict of created output files.
    """
    t0 = time.time()
    os.makedirs(output_dir, exist_ok=True)

    sequence, metadata = load_preprocessed_sequence(sequence_npz)
    labels = metadata["labels"]
    label_available = metadata["label_available"]
    frame_count = sequence.shape[0]
    ed_index = int(metadata["ed_frame_index0"])
    es_index = int(metadata["es_frame_index0"])

    print("=== Loading PointODE direction results ===")
    ed_result = load_direction_result(ed_to_es_dir)
    es_result = load_direction_result(es_to_ed_dir)

    ed_interval = cyclic_interval(ed_index, es_index, frame_count)
    es_interval = cyclic_interval(es_index, ed_index, frame_count)
    _validate_direction("ED->ES", ed_result, ed_interval)
    _validate_direction("ES->ED", es_result, es_interval)

    # Prepare maps
    predicted = np.empty_like(sequence, dtype=np.float32)
    raw_ensemble_labels = np.zeros_like(labels, dtype=np.int16)
    weight_history = []

    print("=== Computing Temporal Distance-Weighted Ensemble ===")
    for t in range(frame_count):
        w_ed, w_es, arc_name = compute_temporal_weights(t, ed_index, es_index, frame_count)
        weight_history.append({"frame_index": t, "w_ed": w_ed, "w_es": w_es, "arc": arc_name})

        if t == ed_index or t == es_index:
            predicted[t] = sequence[t]
            raw_ensemble_labels[t] = labels[t]
            print(f"  Frame {t:02d} [{arc_name}]: Anchor GT (w_ED={w_ed:.2f}, w_ES={w_es:.2f})")
            continue

        # Get label maps from both registration runs
        # Frame t might be in ED_to_ES map or ES_to_ED map
        lbl_ed = ed_result["label_map"].get(t, None)
        lbl_es = es_result["label_map"].get(t, None)
        img_ed = ed_result["image_map"].get(t, sequence[t])
        img_es = es_result["image_map"].get(t, sequence[t])

        # Image ensemble
        predicted[t] = w_ed * img_ed + w_es * img_es

        if lbl_ed is not None and lbl_es is not None:
            # Soft probability blending
            P_ed = label_to_one_hot(lbl_ed, num_classes)
            P_es = label_to_one_hot(lbl_es, num_classes)
            P_ens = w_ed * P_ed + w_es * P_es
            raw_ensemble_labels[t] = np.argmax(P_ens, axis=0).astype(np.int16)
        elif lbl_ed is not None:
            raw_ensemble_labels[t] = lbl_ed
        elif lbl_es is not None:
            raw_ensemble_labels[t] = lbl_es
        else:
            raw_ensemble_labels[t] = labels[t] if label_available[t] else 0

        print(f"  Frame {t:02d} [{arc_name}]: w_ED={w_ed:.2f}, w_ES={w_es:.2f}")

    # ── 1. Save Raw Ensemble Output (BEFORE Smoothing & Sector Correction) ───
    raw_ensemble_path = os.path.join(output_dir, "ensemble_raw_labels_sequence.nii.gz")
    save_nii(raw_ensemble_labels.astype(np.int16), raw_ensemble_path)
    print(f"\n[1/4] Saved RAW Ensemble (Before Correction): {raw_ensemble_path}")

    # ── 2. Run Gaussian Splatting + Sector Correction on Ensemble ────────────
    print("\n[2/4] Applying Gaussian Topology Correction on Ensemble …")
    gauss_labels, gauss_probs, _ = correct_gaussian_sequence(
        raw_ensemble_labels,
        anchor_indices=(ed_index, es_index),
    )
    gauss_path = os.path.join(output_dir, "ensemble_gaussian_labels_sequence.nii.gz")
    save_nii(gauss_labels.astype(np.int16), gauss_path)

    print("[3/4] Applying Sector Area Correction on Ensemble …")
    corrected_labels, _, _ = correct_label_sequence(
        gauss_labels,
        postprocess_mode="sector",
        enforce_rv_myo_attachment=True,
    )
    final_ensemble_path = os.path.join(output_dir, "ensemble_final_labels_sequence.nii.gz")
    save_nii(corrected_labels.astype(np.int16), final_ensemble_path)
    print(f"      Saved FINAL Corrected Ensemble: {final_ensemble_path}")

    # ── 3. Render Comparison GIFs ─────────────────────────────────────────────
    print("\n[4/4] Rendering Comparison GIFs …")
    gif_paths = {}

    # GIF A: Raw Ensemble vs Corrected Ensemble (BEFORE vs AFTER correction)
    gif_a_path = os.path.join(output_dir, "ensemble_before_vs_after_correction.gif")
    gif_paths["ensemble_before_vs_after"] = render_side_by_side_gif(
        sequence=sequence,
        labels_before=raw_ensemble_labels,
        labels_after=corrected_labels,
        title_before="RAW Temporal Ensemble (Before Correction)",
        title_after="FINAL Ensemble (After Gaussian + Sector Correction)",
        output_gif=gif_a_path,
    )
    print(f"      ✓ Rendered GIF (Before vs After Correction): {gif_a_path}")

    # GIF B: Current Bidirectional Stitching vs Final Distance-Weighted Ensemble
    if stitching_nii and os.path.exists(stitching_nii):
        stitching_labels = nib.load(stitching_nii).get_fdata().astype(np.int16)
        if stitching_labels.ndim == 4 and stitching_labels.shape[0] != frame_count:
            stitching_labels = np.moveaxis(stitching_labels, -1, 0)

        gif_b_path = os.path.join(output_dir, "stitching_vs_ensemble_comparison.gif")
        gif_paths["stitching_vs_ensemble"] = render_side_by_side_gif(
            sequence=sequence,
            labels_before=stitching_labels,
            labels_after=corrected_labels,
            title_before="Current Bidirectional Stitching",
            title_after="Temporal Distance-Weighted Ensemble",
            output_gif=gif_b_path,
        )
        print(f"      ✓ Rendered GIF (Stitching vs Ensemble): {gif_b_path}")

    elapsed = time.time() - t0
    print(f"\n--- Temporal Distance-Weighted Ensemble complete in {elapsed:.1f} s ---")

    return {
        "raw_ensemble_nii": raw_ensemble_path,
        "gaussian_ensemble_nii": gauss_path,
        "final_ensemble_nii": final_ensemble_path,
        **gif_paths,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Helper GIF Renderer
# ──────────────────────────────────────────────────────────────────────────────

def render_side_by_side_gif(
        sequence: np.ndarray,
        labels_before: np.ndarray,
        labels_after: np.ndarray,
        title_before: str,
        title_after: str,
        output_gif: str,
        slice_axis: str = "z",
        duration: float = 0.35,
        scale: int = 4) -> str:
    """Render side-by-side comparison GIF between two label sequences."""
    import matplotlib.pyplot as plt

    T = sequence.shape[0]
    axis, slice_idx = resolve_slice_index(labels_after, sequence.shape[1:], slice_axis=slice_axis)

    frames = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    cmap_colors = ["none", "#377eb8", "#4daf4a", "#e41a1c"]  # 1=RV (blue), 2=MYO (green), 3=LV (red)
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(cmap_colors)

    for t in range(T):
        img_t = extract_slice(sequence[t], axis, slice_idx)
        lbl_b = extract_slice(labels_before[t], axis, slice_idx)
        lbl_a = extract_slice(labels_after[t], axis, slice_idx)

        for ax in axes:
            ax.clear()
            ax.axis("off")

        # Frame Before
        axes[0].imshow(img_t, cmap="gray")
        axes[0].imshow(lbl_b, cmap=cmap, vmin=0, vmax=3, alpha=0.55, interpolation="nearest")
        axes[0].set_title(f"{title_before}\nFrame {t+1}/{T}", fontsize=10, color="darkred")

        # Frame After
        axes[1].imshow(img_t, cmap="gray")
        axes[1].imshow(lbl_a, cmap=cmap, vmin=0, vmax=3, alpha=0.55, interpolation="nearest")
        axes[1].set_title(f"{title_after}\nFrame {t+1}/{T}", fontsize=10, color="darkgreen")

        plt.tight_layout()
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(rgba.copy())

    plt.close(fig)
    os.makedirs(os.path.dirname(output_gif), exist_ok=True)
    imageio.mimsave(output_gif, frames, duration=duration, loop=0)
    return output_gif


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Temporal Distance-Weighted Ensemble for 4D Cardiac Labels.")
    p.add_argument("--sequence_npz", type=str, required=True)
    p.add_argument("--ed_to_es_dir", type=str, required=True)
    p.add_argument("--es_to_ed_dir", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--stitching_nii", type=str, default=None)
    return p


def main(args: argparse.Namespace) -> None:
    run_temporal_distance_weighted_ensemble(
        sequence_npz=args.sequence_npz,
        ed_to_es_dir=args.ed_to_es_dir,
        es_to_ed_dir=args.es_to_ed_dir,
        output_dir=args.output_dir,
        stitching_nii=args.stitching_nii,
    )


if __name__ == "__main__":
    main(build_parser().parse_args())
