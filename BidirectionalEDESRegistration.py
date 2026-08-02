import argparse
import copy
import os
import time

import numpy as np
import torch

from SequentialRegistration import (
    dice_score,
    evaluate_sequence_labels,
    filter_patient_paths,
    iter_patient_paths,
    load_preprocessed_sequence,
    mean_contour_distance,
    save_per_frame_metrics,
    save_sequence_result,
    sequence_registration,
    warp_label_sequence,
)
from Utils import save_nii
from VisualizeRegistrationGIF import save_registration_gif


def interval_indices(start_idx, stop_idx):
    step = 1 if stop_idx >= start_idx else -1
    return np.arange(start_idx, stop_idx + step, step, dtype=np.int32)


def require_ed_es(metadata, sequence_len):
    ed_idx = int(metadata.get("ed_frame_index0", -1))
    es_idx = int(metadata.get("es_frame_index0", -1))
    if ed_idx < 0 or es_idx < 0:
        raise ValueError("ED/ES metadata not found. Re-run preprocessing or pass Info.cfg during preprocessing.")
    if ed_idx >= sequence_len or es_idx >= sequence_len:
        raise ValueError("ED/ES index out of range: ED=%d ES=%d sequence_len=%d" % (ed_idx, es_idx, sequence_len))
    if ed_idx == es_idx:
        raise ValueError("ED and ES are the same frame: %d" % ed_idx)
    return ed_idx, es_idx


def labels_to_dict(source_label, warped_labels, selected_indices):
    label_map = {int(selected_indices[0]): source_label.astype(np.int16)}
    for i, frame_idx in enumerate(selected_indices[1:]):
        label_map[int(frame_idx)] = warped_labels[i].astype(np.int16)
    return label_map


def propagate_direction_labels(device, labels, source_idx, result, selected_indices):
    source_label = labels[source_idx].astype(np.int16)
    warped_labels = warp_label_sequence(device, source_label, result["dfs"])
    return labels_to_dict(source_label, warped_labels, selected_indices), warped_labels


def fuse_two_label_maps(ed_label_map, es_label_map, gt_labels, label_available, canonical_indices, eval_labels):
    fused = []
    label_values = np.asarray([0] + list(eval_labels), dtype=np.int16)
    ed_idx = int(canonical_indices[0])
    es_idx = int(canonical_indices[-1])

    for frame_idx in canonical_indices:
        frame_idx = int(frame_idx)
        if frame_idx in (ed_idx, es_idx) and label_available[frame_idx]:
            fused.append(gt_labels[frame_idx].astype(np.int16))
            continue

        candidates = []
        if frame_idx in ed_label_map:
            candidates.append(ed_label_map[frame_idx])
        if frame_idx in es_label_map:
            candidates.append(es_label_map[frame_idx])
        if len(candidates) == 0:
            fused.append(np.zeros_like(gt_labels[0], dtype=np.int16))
            continue

        scores = np.zeros((len(label_values),) + candidates[0].shape, dtype=np.float32)
        for candidate in candidates:
            for i_label, label in enumerate(label_values):
                scores[i_label] += (candidate == label).astype(np.float32)
        scores /= float(len(candidates))
        fused.append(label_values[np.argmax(scores, axis=0)].astype(np.int16))
    return np.stack(fused, axis=0)


def save_fused_label_metrics(savepath, fused_labels, gt_labels, label_available, canonical_indices, eval_labels,
                             voxel_spacing=None):
    if voxel_spacing is None:
        voxel_spacing = (1.0, 1.0, 1.0)
    voxel_spacing = tuple(float(v) for v in np.asarray(voxel_spacing).reshape(-1)[:3])
    rows = []
    for local_idx, frame_idx in enumerate(canonical_indices):
        frame_idx = int(frame_idx)
        if frame_idx >= gt_labels.shape[0] or not label_available[frame_idx]:
            continue
        pred = fused_labels[local_idx]
        target = gt_labels[frame_idx]
        for label in eval_labels:
            mcd_vox = mean_contour_distance(pred, target, label)
            mcd_mm = mean_contour_distance(pred, target, label, spacing=voxel_spacing)
            rows.append([
                frame_idx,
                int(label),
                dice_score(pred, target, label),
                mcd_vox,
                mcd_mm,
            ])
    if len(rows) == 0:
        return None
    output = os.path.join(savepath, "bidirectional_fused_label_metrics.csv")
    np.savetxt(
        output,
        np.asarray(rows, dtype=np.float64),
        delimiter=",",
        header="frame_index,label,dice,mcd_vox,mcd_mm",
        comments="",
    )
    return output


def save_fused_visualization_dir(savepath, ed_result, fused_labels, canonical_indices):
    viz_dir = os.path.join(savepath, "FUSED_ED_to_ES")
    os.makedirs(viz_dir, exist_ok=True)
    for i, warped in enumerate(ed_result["warped"]):
        save_nii(warped.detach().cpu().numpy(), os.path.join(viz_dir, "warped_t%03d.nii.gz" % (i + 1)))
    save_nii(fused_labels[1:].astype(np.int16), os.path.join(viz_dir, "warped_labels_sequence.nii.gz"))
    np.savetxt(os.path.join(viz_dir, "selected_frame_indices.txt"), canonical_indices, fmt="%d")
    return viz_dir


def run_direction(config, device, sequence, selected_indices, savepath, direction_name):
    direction_savepath = os.path.join(savepath, direction_name)
    os.makedirs(direction_savepath, exist_ok=True)

    local_config = copy.copy(config)
    local_config.adaptive_time = False
    local_config.frame_intervals = None
    local_config.max_target_frames = None

    selected_sequence = sequence[selected_indices]
    result = sequence_registration(local_config, device, selected_sequence)
    save_sequence_result(direction_savepath, result)
    np.savetxt(os.path.join(direction_savepath, "selected_frame_indices.txt"), selected_indices, fmt="%d")
    if config.per_frame_eval:
        save_per_frame_metrics(local_config, device, selected_sequence, result, selected_indices, direction_savepath)
    return result, direction_savepath


def process_patient(config, device, patient_path):
    sequence, metadata = load_preprocessed_sequence(patient_path)
    patient_id = metadata["patient_id"]
    ed_idx, es_idx = require_ed_es(metadata, sequence.shape[0])
    labels = metadata.get("labels")
    label_available = metadata.get("label_available")
    if labels is None or label_available is None:
        raise ValueError("Labels are required for bidirectional propagation. Re-run PreprocessACDCSequence.py with GT labels.")
    if not label_available[ed_idx] or not label_available[es_idx]:
        raise ValueError("Both ED and ES labels are required. ED available=%s ES available=%s" % (
            label_available[ed_idx], label_available[es_idx]))

    patient_savepath = os.path.join(config.savepath, patient_id)
    os.makedirs(patient_savepath, exist_ok=True)

    ed_to_es = interval_indices(ed_idx, es_idx)
    es_to_ed = interval_indices(es_idx, ed_idx)
    print("---Bidirectional ED/ES NODEO for %s---" % patient_id)
    print("ED index:", ed_idx, "ES index:", es_idx)
    print("ED->ES interval:", ed_to_es.tolist())
    print("ES->ED interval:", es_to_ed.tolist())

    t0 = time.time()
    ed_result, ed_dir = run_direction(config, device, sequence, ed_to_es, patient_savepath, "ED_to_ES")
    es_result, es_dir = run_direction(config, device, sequence, es_to_ed, patient_savepath, "ES_to_ED")

    ed_label_map, ed_warped_labels = propagate_direction_labels(device, labels, ed_idx, ed_result, ed_to_es)
    es_label_map, es_warped_labels = propagate_direction_labels(device, labels, es_idx, es_result, es_to_ed)

    save_nii(np.concatenate([labels[ed_idx:ed_idx + 1], ed_warped_labels], axis=0).astype(np.int16),
             os.path.join(ed_dir, "propagated_labels_with_source.nii.gz"))
    save_nii(ed_warped_labels.astype(np.int16), os.path.join(ed_dir, "warped_labels_sequence.nii.gz"))
    save_nii(np.concatenate([labels[es_idx:es_idx + 1], es_warped_labels], axis=0).astype(np.int16),
             os.path.join(es_dir, "propagated_labels_with_source.nii.gz"))
    save_nii(es_warped_labels.astype(np.int16), os.path.join(es_dir, "warped_labels_sequence.nii.gz"))

    fused = fuse_two_label_maps(ed_label_map, es_label_map, labels, label_available, ed_to_es, config.eval_labels)
    save_nii(fused.astype(np.int16), os.path.join(patient_savepath, "bidirectional_fused_labels_ED_to_ES.nii.gz"))
    np.savetxt(os.path.join(patient_savepath, "bidirectional_interval_indices.txt"), ed_to_es, fmt="%d")
    fused_viz_dir = save_fused_visualization_dir(patient_savepath, ed_result, fused, ed_to_es)
    metrics_path = save_fused_label_metrics(
        patient_savepath,
        fused,
        labels,
        label_available,
        ed_to_es,
        config.eval_labels,
        voxel_spacing=metadata.get("voxel_spacing"),
    )
    if metrics_path is not None:
        print("---Fused label metrics saved: %s---" % metrics_path)

    if config.save_motion_gif:
        gif_path = os.path.join(patient_savepath, "%s_bidirectional_ED_to_ES.gif" % patient_id)
        save_registration_gif(
            sequence_npz=patient_path,
            result_dir=fused_viz_dir,
            output=gif_path,
            slice_index=config.motion_gif_slice,
            duration=config.gif_duration,
            frame_indices=ed_to_es,
            overlay_labels=config.gif_overlay_labels,
            overlay_alpha=config.gif_overlay_alpha,
            contour_only=config.gif_label_contours,
            show_label_masks=config.gif_show_label_masks,
            smooth_predicted_labels=config.gif_smooth_predicted_labels,
            predicted_label_smoothing_sigma=config.gif_predicted_label_smoothing_sigma,
            include_source_frame=config.gif_include_source_frame,
        )
        print("---ED->ES GIF saved: %s---" % gif_path)

    print("Bidirectional running time:", time.time() - t0)
    print("---Bidirectional results saved: %s---" % patient_savepath)


def main(config):
    device = torch.device(config.device)
    patient_paths = filter_patient_paths(iter_patient_paths(config.sequence_patterns), patient_ids=config.patient_ids)
    if config.max_patients is not None:
        patient_paths = patient_paths[:config.max_patients]
    if len(patient_paths) == 0:
        raise FileNotFoundError("No preprocessed sequence files matched: %s" % config.sequence_patterns)
    for patient_path in patient_paths:
        process_patient(config, device, patient_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--savepath", type=str, default="./result_bidirectional_edes")
    parser.add_argument("--sequence_patterns", type=str, nargs="+", default=["./preprocessed_sequences/*_sequence.npz"])
    parser.add_argument("--patient_ids", type=str, nargs="+", default=None)
    parser.add_argument("--max_patients", type=int, default=None)

    parser.add_argument("--ds", type=int, default=2)
    parser.add_argument("--bs", type=int, default=16)
    parser.add_argument("--network", type=str, default="monai_unet",
                        choices=["conv", "brainnet", "mlp", "monai_unet", "nestedmorph"])
    parser.add_argument("--base_channels", type=int, default=16)
    parser.add_argument("--monai_channels", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--monai_strides", type=int, nargs="+", default=[2, 2, 2])
    parser.add_argument("--monai_num_res_units", type=int, default=2)
    parser.add_argument("--nestedmorph_channels", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--nestedmorph_heads", type=int, default=1)
    parser.add_argument("--nestedmorph_blocks", type=int, default=1)
    parser.add_argument("--mlp_hidden_channels", type=int, default=256)
    parser.add_argument("--mlp_hidden_layers", type=int, default=4)
    parser.add_argument("--mlp_chunk_size", type=int, default=262144)
    parser.add_argument("--velocity_scale", type=float, default=0.6)
    parser.add_argument("--time_channels", type=int, default=1)
    parser.add_argument("--time_encoding", type=str, default="raw", choices=["raw", "fourier"])
    parser.add_argument("--time_condition_scale", type=float, default=0.0)
    parser.add_argument("--smoothing_kernel", type=str, default="AK")
    parser.add_argument("--smoothing_win", type=int, default=5)
    parser.add_argument("--smoothing_pass", type=int, default=1)

    parser.add_argument("--steps_per_interval", type=int, default=8)
    parser.add_argument("--ode_solver", type=str, default="RK", choices=["Euler", "RK", "ERK", "ESRK", "RK4"])
    parser.add_argument("--no_adjoint", action="store_true")
    parser.add_argument("--STEP_SIZE", type=float, default=0.001)
    parser.add_argument("--epoches", type=int, default=500)
    parser.add_argument("--NCC_win", type=int, default=21)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--lambda_J", type=float, default=3.5)
    parser.add_argument("--lambda_Jvol", type=float, default=0.0)
    parser.add_argument("--lambda_df", type=float, default=0.2)
    parser.add_argument("--lambda_v", type=float, default=0.00005)
    parser.add_argument("--lambda_mse", type=float, default=0.0)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--print_every", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda:0")

    parser.add_argument("--eval_labels", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--per_frame_eval", action="store_true")
    parser.add_argument("--save_motion_gif", action="store_true")
    parser.add_argument("--motion_gif_slice", type=int, default=None)
    parser.add_argument("--gif_duration", type=float, default=0.35)
    parser.add_argument("--gif_overlay_labels", action="store_true")
    parser.add_argument("--gif_overlay_alpha", type=float, default=0.45)
    parser.add_argument("--gif_label_contours", action="store_true")
    parser.add_argument("--gif_show_label_masks", action="store_true")
    parser.add_argument("--gif_smooth_predicted_labels", action="store_true")
    parser.add_argument("--gif_predicted_label_smoothing_sigma", type=float, default=0.8)
    parser.add_argument("--gif_include_source_frame", action="store_true")
    main(parser.parse_args())
