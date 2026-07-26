import argparse
import glob
import os
import time

import numpy as np
import torch
from scipy import ndimage

from Loss import NCC, JacboianDet, jacobian_volume_loss, magnitude_loss, neg_Jdet_loss, smoothloss_loss
from Network import BrainNet, ConvTimeNet, MonaiUNetTimeNet, PerVoxelMLPNet
from NeuralODE import SequentialNeuralODE
from Utils import SpatialTransformer, generate_grid3D_tensor, save_nii


def fit_ncc_window(win, shape):
    max_odd = min(shape)
    if max_odd % 2 == 0:
        max_odd -= 1
    return max(3, min(win, max_odd))


def build_frame_times(num_frames, adaptive=False, frame_intervals=None):
    if frame_intervals is None or not adaptive:
        return torch.arange(num_frames).float()

    intervals = np.asarray(frame_intervals, dtype=np.float32)
    if intervals.size != num_frames - 1:
        raise ValueError("frame_intervals must have num_frames - 1 values")
    times = np.concatenate([[0.0], np.cumsum(intervals)])
    return torch.from_numpy(times).float()


def sequence_registration(config, device, sequence):
    im_shape = sequence.shape[1:]
    sequence = torch.from_numpy(sequence).to(device).float().unsqueeze(1)
    moving = sequence[0:1]
    fixed = sequence[1:]

    if config.network == "conv":
        network = ConvTimeNet(img_sz=im_shape,
                              smoothing_kernel=config.smoothing_kernel,
                              smoothing_win=config.smoothing_win,
                              smoothing_pass=config.smoothing_pass,
                              time_channels=config.time_channels,
                              base_channels=config.base_channels,
                              velocity_scale=config.velocity_scale).to(device)
    elif config.network == "monai_unet":
        network = MonaiUNetTimeNet(img_sz=im_shape,
                                   smoothing_kernel=config.smoothing_kernel,
                                   smoothing_win=config.smoothing_win,
                                   smoothing_pass=config.smoothing_pass,
                                   time_channels=config.time_channels,
                                   channels=config.monai_channels,
                                   strides=config.monai_strides,
                                   num_res_units=config.monai_num_res_units,
                                   velocity_scale=config.velocity_scale).to(device)
    elif config.network == "mlp":
        network = PerVoxelMLPNet(img_sz=im_shape,
                                 smoothing_kernel=config.smoothing_kernel,
                                 smoothing_win=config.smoothing_win,
                                 smoothing_pass=config.smoothing_pass,
                                 time_channels=config.time_channels,
                                 hidden_channels=config.mlp_hidden_channels,
                                 hidden_layers=config.mlp_hidden_layers,
                                 velocity_scale=config.velocity_scale,
                                 chunk_size=config.mlp_chunk_size).to(device)
    else:
        network = BrainNet(img_sz=im_shape,
                           smoothing_kernel=config.smoothing_kernel,
                           smoothing_win=config.smoothing_win,
                           smoothing_pass=config.smoothing_pass,
                           ds=config.ds,
                           bs=config.bs,
                           time_channels=config.time_channels).to(device)

    ode_train = SequentialNeuralODE(
        network,
        steps_per_interval=config.steps_per_interval,
        step_size=config.STEP_SIZE,
        ode_solve=config.ode_solver,
        use_adjoint=not config.no_adjoint,
    ).to(device)
    optimizer = torch.optim.Adam(ode_train.parameters(), lr=config.lr, amsgrad=True)
    loss_NCC = NCC(win=fit_ncc_window(config.NCC_win, im_shape))

    scale_factor = torch.tensor(im_shape).to(device).view(1, 3, 1, 1, 1) * 1.
    st = SpatialTransformer(im_shape).to(device)
    grid = generate_grid3D_tensor(im_shape).unsqueeze(0).to(device)
    grid_voxel = (grid + 1.) / 2. * scale_factor
    frame_times = build_frame_times(sequence.size(0),
                                    adaptive=config.adaptive_time,
                                    frame_intervals=config.frame_intervals).to(device)

    best_loss = None
    best = None
    for epoch in range(config.epoches):
        all_phi, all_v = ode_train(grid, frame_times)
        all_phi_voxel = (all_phi + 1.) / 2. * scale_factor

        loss_sim = torch.zeros((), dtype=torch.float32, device=device)
        loss_mse = torch.zeros((), dtype=torch.float32, device=device)
        loss_J = torch.zeros((), dtype=torch.float32, device=device)
        loss_df = torch.zeros((), dtype=torch.float32, device=device)
        warped_frames = []
        dfs = []
        dfs_with_grid = []

        for frame_idx in range(1, sequence.size(0)):
            df = all_phi_voxel[frame_idx] - grid_voxel
            warped, df_with_grid = st(moving, df, return_phi=True)
            target = fixed[frame_idx - 1:frame_idx]
            loss_sim = loss_sim + loss_NCC(warped, target)
            loss_mse = loss_mse + torch.mean((warped - target) ** 2)
            loss_J = loss_J + neg_Jdet_loss(df_with_grid)
            loss_df = loss_df + smoothloss_loss(df)
            warped_frames.append(warped.detach())
            dfs.append(df.detach())
            dfs_with_grid.append(df_with_grid.detach())

        num_targets = sequence.size(0) - 1
        loss_sim = loss_sim / num_targets
        loss_mse = config.lambda_mse * loss_mse / num_targets
        loss_J = config.lambda_J * loss_J / num_targets
        loss_df = config.lambda_df * loss_df / num_targets
        loss_v = config.lambda_v * magnitude_loss(all_v)
        loss = loss_sim + loss_mse + loss_J + loss_df + loss_v

        optimizer.zero_grad()
        loss.backward()
        if config.grad_clip is not None and config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(ode_train.parameters(), config.grad_clip)
        optimizer.step()

        if (epoch + 1) % config.print_every == 0:
            last_df_mag = torch.sqrt((dfs[-1] ** 2).sum(dim=1)).detach()
            print("Iteration: {0} Loss_sim: {1:.3e} loss_mse: {2:.3e} loss_J: {3:.3e} loss_df: {4:.3e} df_mean: {5:.3e} df_max: {6:.3e}".format(
                epoch + 1,
                loss_sim.item(),
                loss_mse.item(),
                loss_J.item(),
                loss_df.item(),
                last_df_mag.mean().item(),
                last_df_mag.max().item(),
            ))

        if best_loss is None or loss.item() < best_loss:
            best_loss = loss.item()
            best = {
                "dfs": torch.cat(dfs, dim=0).detach().clone(),
                "dfs_with_grid": torch.cat(dfs_with_grid, dim=0).detach().clone(),
                "warped": torch.cat(warped_frames, dim=0).squeeze(1).detach().clone(),
                "loss": best_loss,
            }

    return best


def save_sequence_result(savepath, result):
    os.makedirs(savepath, exist_ok=True)
    for i in range(result["dfs"].size(0)):
        df = result["dfs"][i:i + 1]
        warped = result["warped"][i]
        save_nii(df.permute(2, 3, 4, 0, 1).detach().cpu().numpy(), os.path.join(savepath, "df_t%03d.nii.gz" % (i + 1)))
        save_nii(warped.detach().cpu().numpy(), os.path.join(savepath, "warped_t%03d.nii.gz" % (i + 1)))


def save_per_frame_metrics(config, device, sequence, result, selected_indices, savepath):
    loss_ncc = NCC(win=fit_ncc_window(config.NCC_win, sequence.shape[1:]))
    rows = []
    for i, target_idx in enumerate(selected_indices[1:]):
        warped = result["warped"][i:i + 1].unsqueeze(1).to(device).float()
        target = torch.from_numpy(sequence[i + 1:i + 2]).to(device).float().unsqueeze(1)
        df = result["dfs"][i:i + 1]
        df_mag = torch.sqrt((df ** 2).sum(dim=1))
        jdet = JacboianDet(result["dfs_with_grid"][i:i + 1]).detach()
        rows.append([
            int(i + 1),
            int(target_idx),
            float(loss_ncc(warped, target).item()),
            float(torch.mean((warped - target) ** 2).item()),
            float((jdet < 0).float().mean().item()),
            float(jacobian_volume_loss(result["dfs_with_grid"][i:i + 1]).item()),
            float(df_mag.mean().item()),
            float(df_mag.max().item()),
        ])

    output = os.path.join(savepath, "per_frame_metrics.csv")
    np.savetxt(
        output,
        np.asarray(rows, dtype=np.float64),
        delimiter=",",
        header="step,target_frame_index,ncc_loss,mse,negative_jacobian_ratio,mean_abs_abs_jdet_minus_1,df_mean,df_max",
        comments="",
    )
    return output


def dice_score(pred, target, label):
    pred_mask = pred == label
    target_mask = target == label
    denom = pred_mask.sum() + target_mask.sum()
    if denom == 0:
        return np.nan
    return 2.0 * np.logical_and(pred_mask, target_mask).sum() / denom


def surface_mask(mask):
    if not np.any(mask):
        return mask
    eroded = ndimage.binary_erosion(mask, structure=np.ones((3, 3, 3)), border_value=0)
    return np.logical_and(mask, np.logical_not(eroded))


def mean_contour_distance(pred, target, label, spacing=(1.0, 1.0, 1.0)):
    pred_surface = surface_mask(pred == label)
    target_surface = surface_mask(target == label)
    if not np.any(pred_surface) or not np.any(target_surface):
        return np.nan
    dist_to_target = ndimage.distance_transform_edt(np.logical_not(target_surface), sampling=spacing)
    dist_to_pred = ndimage.distance_transform_edt(np.logical_not(pred_surface), sampling=spacing)
    return 0.5 * (dist_to_target[pred_surface].mean() + dist_to_pred[target_surface].mean())


def warp_label_sequence(device, source_label, dfs):
    source = torch.from_numpy(source_label).to(device).float().unsqueeze(0).unsqueeze(0)
    st_label = SpatialTransformer(source_label.shape, mode='nearest').to(device)
    warped = []
    with torch.no_grad():
        for i in range(dfs.size(0)):
            warped_label = st_label(source, dfs[i:i + 1], return_phi=False)
            warped.append(warped_label.squeeze().detach().cpu().numpy().round().astype(np.int16))
    return np.stack(warped, axis=0)


def evaluate_sequence_labels(config, device, result, labels, label_available, selected_indices, savepath):
    source_original_idx = int(selected_indices[0])
    if source_original_idx >= labels.shape[0] or not label_available[source_original_idx]:
        print("Label evaluation skipped: source frame has no label.")
        return

    warped_labels = warp_label_sequence(device, labels[source_original_idx], result["dfs"])
    save_nii(warped_labels.astype(np.int16), os.path.join(savepath, "warped_labels_sequence.nii.gz"))

    metric_rows = []
    eval_labels = config.eval_labels
    for local_idx, target_original_idx in enumerate(selected_indices[1:]):
        if target_original_idx >= labels.shape[0] or not label_available[target_original_idx]:
            continue
        pred = warped_labels[local_idx]
        target = labels[target_original_idx]
        for label in eval_labels:
            metric_rows.append([
                int(target_original_idx),
                int(label),
                dice_score(pred, target, label),
                mean_contour_distance(pred, target, label),
            ])

    if len(metric_rows) > 0:
        metrics = np.asarray(metric_rows, dtype=np.float64)
        np.savetxt(
            os.path.join(savepath, "label_metrics.csv"),
            metrics,
            delimiter=",",
            header="frame_index,label,dice,mcd_vox",
            comments="",
        )
        print("Label Dice mean: %.4f MCD mean: %.4f" % (
            np.nanmean(metrics[:, 2]),
            np.nanmean(metrics[:, 3]),
        ))

    jacobian_rows = []
    for i in range(result["dfs_with_grid"].size(0)):
        jdet = JacboianDet(result["dfs_with_grid"][i:i + 1]).detach()
        neg_ratio = (jdet < 0).float().mean().item()
        jvol = jacobian_volume_loss(result["dfs_with_grid"][i:i + 1]).item()
        jacobian_rows.append([int(selected_indices[i + 1]), neg_ratio, jvol])
    np.savetxt(
        os.path.join(savepath, "jacobian_metrics.csv"),
        np.asarray(jacobian_rows, dtype=np.float64),
        delimiter=",",
        header="frame_index,negative_jacobian_ratio,mean_abs_abs_jdet_minus_1",
        comments="",
    )


def iter_patient_paths(patterns):
    paths = []
    for pattern in patterns:
        paths.extend(glob.glob(pattern))
    return sorted(set(paths))


def patient_id_from_sequence_path(path):
    name = os.path.basename(path)
    if name.endswith("_sequence.npz"):
        return name[:-len("_sequence.npz")]
    return os.path.splitext(name)[0]


def filter_patient_paths(paths, patient_ids=None):
    if not patient_ids:
        return paths
    wanted = set(patient_ids)
    selected = []
    for path in paths:
        patient_id = patient_id_from_sequence_path(path)
        if patient_id in wanted or os.path.basename(path) in wanted:
            selected.append(path)
    missing = sorted(wanted - {patient_id_from_sequence_path(path) for path in selected} - {os.path.basename(path) for path in selected})
    if missing:
        raise FileNotFoundError("Requested patient ids not found in sequence_patterns: %s" % ", ".join(missing))
    return selected


def load_preprocessed_sequence(path):
    data = np.load(path, allow_pickle=False)
    sequence = data["sequence"].astype(np.float32)
    if sequence.ndim != 4:
        raise ValueError("Expected preprocessed sequence shape [T, X, Y, Z], got %s from %s" % (sequence.shape, path))
    patient_id = str(data["patient_id"]) if "patient_id" in data else os.path.basename(path).replace("_sequence.npz", "")
    metadata = {
        "patient_id": patient_id,
        "roi_start": data["roi_start"] if "roi_start" in data else None,
        "roi_stop": data["roi_stop"] if "roi_stop" in data else None,
        "original_shape": data["original_shape"] if "original_shape" in data else None,
        "source_path": str(data["source_path"]) if "source_path" in data else None,
        "ed_frame_index0": int(data["ed_frame_index0"]) if "ed_frame_index0" in data else -1,
        "es_frame_index0": int(data["es_frame_index0"]) if "es_frame_index0" in data else -1,
    }
    if "labels" in data and "label_available" in data:
        metadata["labels"] = data["labels"].astype(np.int16)
        metadata["label_available"] = data["label_available"].astype(bool)
    return sequence, metadata


def read_acdc_info_from_path(info_path):
    if info_path is None or not os.path.exists(info_path):
        return {}
    info = {}
    with open(info_path, "r") as f:
        for line in f:
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            info[key.strip()] = value.strip()
    return info


def read_acdc_info(source_path):
    if source_path is None:
        return {}
    return read_acdc_info_from_path(os.path.join(os.path.dirname(source_path), "Info.cfg"))


def info_from_config(metadata, config):
    if config.info_path is not None:
        return read_acdc_info_from_path(config.info_path)
    if config.info_dir is not None:
        patient_id = metadata["patient_id"]
        candidates = [
            os.path.join(config.info_dir, patient_id, "Info.cfg"),
            os.path.join(config.info_dir, "Info.cfg"),
        ]
        for path in candidates:
            info = read_acdc_info_from_path(path)
            if info:
                return info
    return read_acdc_info(metadata.get("source_path"))


def metadata_frame_index0(metadata, key, config):
    stored_key = "%s_frame_index0" % key.lower()
    if metadata.get(stored_key, -1) >= 0:
        return metadata[stored_key]
    info = info_from_config(metadata, config)
    if key in info:
        return int(info[key]) - 1
    return -1


def select_sequence_window(sequence, metadata, config):
    if config.source_frame_index is not None:
        source_idx = config.source_frame_index
    elif config.source_frame == "ed":
        source_idx = metadata_frame_index0(metadata, "ED", config)
    elif config.source_frame == "es":
        source_idx = metadata_frame_index0(metadata, "ES", config)
    else:
        source_idx = 0

    if source_idx < 0 or source_idx >= sequence.shape[0]:
        raise ValueError(
            "Invalid source frame index %s for sequence with %d frames. "
            "The .npz may not contain ED/ES metadata, and Info.cfg was not found. "
            "Pass --info_path /path/to/Info.cfg, --info_dir /path/to/database/training, "
            "or pass --source_frame_index directly using 0-based indexing." % (source_idx, sequence.shape[0])
        )

    if config.target_after_source:
        selected_indices = np.arange(source_idx, sequence.shape[0])
    else:
        selected_indices = np.concatenate([[source_idx], np.delete(np.arange(sequence.shape[0]), source_idx)])

    if config.max_target_frames is not None:
        selected_indices = selected_indices[:config.max_target_frames + 1]

    if selected_indices.size < 2:
        raise ValueError("Need at least one target frame after source frame %d" % source_idx)

    return sequence[selected_indices], source_idx, selected_indices


def main(config):
    device = torch.device(config.device)
    patient_paths = iter_patient_paths(config.sequence_patterns)
    patient_paths = filter_patient_paths(patient_paths, patient_ids=config.patient_ids)
    if config.max_patients is not None:
        patient_paths = patient_paths[:config.max_patients]
    if len(patient_paths) == 0:
        raise FileNotFoundError("No preprocessed sequence files matched: %s" % config.sequence_patterns)

    for patient_path in patient_paths:
        sequence, metadata = load_preprocessed_sequence(patient_path)
        patient_id = metadata["patient_id"]
        sequence, source_idx, selected_indices = select_sequence_window(sequence, metadata, config)
        print("---Sequential NODEO for %s---" % patient_id)
        print("Input preprocessed shape:", sequence.shape, "ROI:", metadata["roi_start"], metadata["roi_stop"])
        print("Source frame index:", source_idx, "selected original frame indices:", selected_indices.tolist())
        t = time.time()
        result = sequence_registration(config, device, sequence)
        runtime = time.time() - t
        patient_savepath = os.path.join(config.savepath, patient_id)
        save_sequence_result(patient_savepath, result)
        np.savetxt(os.path.join(patient_savepath, "selected_frame_indices.txt"), selected_indices, fmt="%d")
        if config.per_frame_eval:
            metrics_path = save_per_frame_metrics(config, device, sequence, result, selected_indices, patient_savepath)
            print("---Per-frame metrics saved: %s---" % metrics_path)
        if "labels" in metadata:
            evaluate_sequence_labels(
                config,
                device,
                result,
                metadata["labels"],
                metadata["label_available"],
                selected_indices,
                patient_savepath,
            )
        if config.gif_dir is not None:
            from VisualizeRegistrationGIF import save_registration_gif
            gif_path = os.path.join(config.gif_dir, "%s_registration.gif" % patient_id)
            save_registration_gif(
                sequence_npz=patient_path,
                result_dir=patient_savepath,
                output=gif_path,
                slice_index=config.gif_slice,
                duration=config.gif_duration,
                frame_indices=selected_indices,
                overlay_labels=config.gif_overlay_labels,
                overlay_alpha=config.gif_overlay_alpha,
                contour_only=config.gif_label_contours,
                show_label_masks=config.gif_show_label_masks,
                smooth_predicted_labels=config.gif_smooth_predicted_labels,
                predicted_label_smoothing_sigma=config.gif_predicted_label_smoothing_sigma,
                include_source_frame=config.gif_include_source_frame,
            )
            print("---GIF Saved: %s---" % gif_path)
        if config.save_motion_gif:
            from VisualizeRegistrationGIF import save_registration_gif
            gif_dir = config.motion_gif_dir if config.motion_gif_dir is not None else patient_savepath
            gif_path = os.path.join(gif_dir, "%s_motion.gif" % patient_id)
            save_registration_gif(
                sequence_npz=patient_path,
                result_dir=patient_savepath,
                output=gif_path,
                slice_index=config.motion_gif_slice,
                duration=config.gif_duration,
                frame_indices=selected_indices,
                overlay_labels=config.gif_overlay_labels,
                overlay_alpha=config.gif_overlay_alpha,
                contour_only=config.gif_label_contours,
                show_label_masks=config.gif_show_label_masks,
                smooth_predicted_labels=config.gif_smooth_predicted_labels,
                predicted_label_smoothing_sigma=config.gif_predicted_label_smoothing_sigma,
                include_source_frame=config.gif_include_source_frame,
            )
            print("---Motion GIF Saved: %s---" % gif_path)
        if config.panel_dir is not None:
            from VisualizeRegistrationPanel import save_registration_panels
            panel_savepath = os.path.join(config.panel_dir, patient_id)
            outputs = save_registration_panels(
                sequence_npz=patient_path,
                result_dir=patient_savepath,
                output_dir=panel_savepath,
                slice_index=config.panel_slice,
                frame_indices=selected_indices,
                max_panels=config.max_panels,
            )
            print("---Panel PNG Saved: %d files in %s---" % (len(outputs), panel_savepath))
        print("Best loss: %.6f" % result["loss"])
        print("Sequential Registration Running Time:", runtime)
        print("---Results Saved: %s---" % patient_savepath)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--savepath", type=str, default="./result_sequence")
    parser.add_argument("--sequence_patterns", type=str, nargs="+", default=["./preprocessed_sequences/*_sequence.npz"])
    parser.add_argument("--patient_ids", type=str, nargs="+", default=None,
                        help="Run only selected patients, e.g. --patient_ids patient001 patient014.")
    parser.add_argument("--max_patients", type=int, default=None)
    parser.add_argument("--source_frame", type=str, default="first", choices=["first", "ed", "es"])
    parser.add_argument("--source_frame_index", type=int, default=None)
    parser.add_argument("--info_path", type=str, default=None)
    parser.add_argument("--info_dir", type=str, default=None)
    parser.add_argument("--target_after_source", action="store_true", default=True)
    parser.add_argument("--max_target_frames", type=int, default=None)
    parser.add_argument("--adaptive_time", action="store_true")
    parser.add_argument("--frame_intervals", type=float, nargs="+", default=None)

    parser.add_argument("--ds", type=int, default=2)
    parser.add_argument("--bs", type=int, default=16)
    parser.add_argument("--network", type=str, default="monai_unet", choices=["conv", "brainnet", "mlp", "monai_unet"])
    parser.add_argument("--base_channels", type=int, default=16)
    parser.add_argument("--monai_channels", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--monai_strides", type=int, nargs="+", default=[2, 2, 2])
    parser.add_argument("--monai_num_res_units", type=int, default=2)
    parser.add_argument("--mlp_hidden_channels", type=int, default=256)
    parser.add_argument("--mlp_hidden_layers", type=int, default=4)
    parser.add_argument("--mlp_chunk_size", type=int, default=262144)
    parser.add_argument("--velocity_scale", type=float, default=0.7)
    parser.add_argument("--time_channels", type=int, default=3)
    parser.add_argument("--smoothing_kernel", type=str, default="AK")
    parser.add_argument("--smoothing_win", type=int, default=5)
    parser.add_argument("--smoothing_pass", type=int, default=1)

    parser.add_argument("--steps_per_interval", type=int, default=8)
    parser.add_argument("--ode_solver", type=str, default="Euler", choices=["Euler", "RK", "ERK", "ESRK", "RK4"])
    parser.add_argument("--no_adjoint", action="store_true")
    parser.add_argument("--STEP_SIZE", type=float, default=0.001)
    parser.add_argument("--epoches", type=int, default=500)
    parser.add_argument("--NCC_win", type=int, default=21)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--lambda_J", type=float, default=3.5)
    parser.add_argument("--lambda_df", type=float, default=0.1)
    parser.add_argument("--lambda_v", type=float, default=0.00005)
    parser.add_argument("--lambda_mse", type=float, default=0.000005)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--print_every", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--gif_dir", type=str, default=None)
    parser.add_argument("--gif_slice", type=int, default=None)
    parser.add_argument("--gif_duration", type=float, default=0.35)
    parser.add_argument("--gif_overlay_labels", action="store_true")
    parser.add_argument("--gif_overlay_alpha", type=float, default=0.45)
    parser.add_argument("--gif_label_contours", action="store_true")
    parser.add_argument("--gif_show_label_masks", action="store_true")
    parser.add_argument("--gif_smooth_predicted_labels", action="store_true")
    parser.add_argument("--gif_predicted_label_smoothing_sigma", type=float, default=0.8)
    parser.add_argument("--gif_include_source_frame", action="store_true")
    parser.add_argument("--save_motion_gif", action="store_true")
    parser.add_argument("--motion_gif_dir", type=str, default=None)
    parser.add_argument("--motion_gif_slice", type=int, default=None)
    parser.add_argument("--panel_dir", type=str, default=None)
    parser.add_argument("--panel_slice", type=int, default=None)
    parser.add_argument("--max_panels", type=int, default=None)
    parser.add_argument("--eval_labels", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--per_frame_eval", action="store_true")

    main(parser.parse_args())
