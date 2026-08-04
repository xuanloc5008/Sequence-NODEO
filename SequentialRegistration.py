import argparse
import glob
import os
import time

import numpy as np
import torch
from scipy import ndimage

from Loss import NCC, JacboianDet, jacobian_volume_loss, magnitude_loss, neg_Jdet_loss, smoothloss_loss
from Network import BrainNet, ConvTimeNet, MonaiUNetTimeNet, NestedMorphTimeNet, PerVoxelMLPNet
from NeuralODE import SequentialNeuralODE
from Utils import SpatialTransformer, generate_grid_tensor, save_nii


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


def resolve_2d_slice(sequence, metadata, config):
    if config.registration_dim != 2:
        return sequence, None
    if sequence.ndim != 4:
        raise ValueError("--registration_dim 2 expects sequence shape [T, X, Y, Z], got %s" % (sequence.shape,))
    slice_index = config.slice_index
    if slice_index is None:
        labels = metadata.get("labels")
        label_available = metadata.get("label_available")
        if labels is not None and label_available is not None and np.any(label_available):
            mask = np.any(labels[label_available] == config.slice_label, axis=0)
            z_nonzero = np.where(np.any(mask, axis=(0, 1)))[0]
            if z_nonzero.size > 0:
                slice_index = int(round((int(z_nonzero.min()) + int(z_nonzero.max())) / 2.0))
        if slice_index is None:
            slice_index = sequence.shape[3] // 2
    if slice_index < 0 or slice_index >= sequence.shape[3]:
        raise ValueError("slice_index %d out of range for sequence with %d slices" % (slice_index, sequence.shape[3]))
    return sequence[:, :, :, slice_index], int(slice_index)


def label_sequence_for_registration(metadata, config, slice_index):
    labels = metadata["labels"]
    voxel_spacing = metadata.get("voxel_spacing")
    if config.registration_dim == 2:
        if slice_index is None:
            raise ValueError("2D label evaluation requires a resolved slice_index")
        labels = labels[:, :, :, slice_index]
        if voxel_spacing is not None:
            voxel_spacing = np.asarray(voxel_spacing, dtype=np.float32)[:2]
    return labels, voxel_spacing


def sequence_registration(config, device, sequence):
    im_shape = sequence.shape[1:]
    spatial_dims = len(im_shape)
    if spatial_dims == 2 and config.network in ("conv", "brainnet", "nestedmorph"):
        raise ValueError("--registration_dim 2 currently supports --network monai_unet or --network mlp.")
    sequence = torch.from_numpy(sequence).to(device).float().unsqueeze(1)
    moving = sequence[0:1]
    fixed = sequence[1:]
    frame_times = build_frame_times(sequence.size(0),
                                    adaptive=config.adaptive_time,
                                    frame_intervals=config.frame_intervals).to(device)
    if config.time_condition_scale > 0:
        time_condition_scale = config.time_condition_scale
    else:
        time_span = torch.abs(frame_times[-1] - frame_times[0]).item()
        time_condition_scale = max(time_span, 1.0)

    if config.network == "conv":
        network = ConvTimeNet(img_sz=im_shape,
                              smoothing_kernel=config.smoothing_kernel,
                              smoothing_win=config.smoothing_win,
                              smoothing_pass=config.smoothing_pass,
                              time_channels=config.time_channels,
                              time_encoding=config.time_encoding,
                              time_scale=time_condition_scale,
                              base_channels=config.base_channels,
                              velocity_scale=config.velocity_scale).to(device)
    elif config.network == "monai_unet":
        network = MonaiUNetTimeNet(img_sz=im_shape,
                                   smoothing_kernel=config.smoothing_kernel,
                                   smoothing_win=config.smoothing_win,
                                   smoothing_pass=config.smoothing_pass,
                                   time_channels=config.time_channels,
                                   time_encoding=config.time_encoding,
                                   time_scale=time_condition_scale,
                                   channels=config.monai_channels,
                                   strides=config.monai_strides,
                                   num_res_units=config.monai_num_res_units,
                                   velocity_scale=config.velocity_scale).to(device)
    elif config.network == "nestedmorph":
        network = NestedMorphTimeNet(img_sz=im_shape,
                                     smoothing_kernel=config.smoothing_kernel,
                                     smoothing_win=config.smoothing_win,
                                     smoothing_pass=config.smoothing_pass,
                                     time_channels=config.time_channels,
                                     time_encoding=config.time_encoding,
                                     time_scale=time_condition_scale,
                                     channels=config.nestedmorph_channels,
                                     head_count=config.nestedmorph_heads,
                                     blocks_per_stage=config.nestedmorph_blocks,
                                     velocity_scale=config.velocity_scale).to(device)
    elif config.network == "mlp":
        network = PerVoxelMLPNet(img_sz=im_shape,
                                 smoothing_kernel=config.smoothing_kernel,
                                 smoothing_win=config.smoothing_win,
                                 smoothing_pass=config.smoothing_pass,
                                 time_channels=config.time_channels,
                                 time_encoding=config.time_encoding,
                                 time_scale=time_condition_scale,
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
                           time_channels=config.time_channels,
                           time_encoding=config.time_encoding,
                           time_scale=time_condition_scale).to(device)

    ode_train = SequentialNeuralODE(
        network,
        steps_per_interval=config.steps_per_interval,
        step_size=config.STEP_SIZE,
        ode_solve=config.ode_solver,
        use_adjoint=not config.no_adjoint,
    ).to(device)
    optimizer = torch.optim.Adam(ode_train.parameters(), lr=config.lr, amsgrad=True)
    loss_NCC = NCC(win=fit_ncc_window(config.NCC_win, im_shape))

    scale_factor = torch.tensor(im_shape).to(device).view(1, spatial_dims, *([1] * spatial_dims)) * 1.
    st = SpatialTransformer(im_shape).to(device)
    grid = generate_grid_tensor(im_shape).unsqueeze(0).to(device)
    grid_voxel = (grid + 1.) / 2. * scale_factor
    best_loss = None
    best = None
    for epoch in range(config.epoches):
        all_phi, all_v = ode_train(grid, frame_times)
        all_phi_voxel = (all_phi + 1.) / 2. * scale_factor

        loss_sim = torch.zeros((), dtype=torch.float32, device=device)
        loss_mse = torch.zeros((), dtype=torch.float32, device=device)
        loss_J = torch.zeros((), dtype=torch.float32, device=device)
        loss_Jvol = torch.zeros((), dtype=torch.float32, device=device)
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
            loss_Jvol = loss_Jvol + jacobian_volume_loss(df_with_grid)
            loss_df = loss_df + smoothloss_loss(df)
            warped_frames.append(warped.detach())
            dfs.append(df.detach())
            dfs_with_grid.append(df_with_grid.detach())

        num_targets = sequence.size(0) - 1
        loss_sim = loss_sim / num_targets
        loss_mse = config.lambda_mse * loss_mse / num_targets
        loss_J = config.lambda_J * loss_J / num_targets
        loss_Jvol = config.lambda_Jvol * loss_Jvol / num_targets
        loss_df = config.lambda_df * loss_df / num_targets
        loss_v = config.lambda_v * magnitude_loss(all_v)
        loss = loss_sim + loss_mse + loss_J + loss_Jvol + loss_df + loss_v

        if not torch.isfinite(loss):
            message = (
                "Non-finite training loss at iteration %d. "
                "This usually means the deformation field became unstable; try a smaller "
                "--lr, --velocity_scale, or --STEP_SIZE, or use --ode_solver RK/ERK/RK4."
                % (epoch + 1)
            )
            if best is not None:
                print(message)
                print("Returning best finite checkpoint with loss %.6f." % best_loss)
                break
            raise RuntimeError(message)

        optimizer.zero_grad()
        loss.backward()
        if config.grad_clip is not None and config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(ode_train.parameters(), config.grad_clip)
        optimizer.step()

        if (epoch + 1) % config.print_every == 0:
            last_df_mag = torch.sqrt((dfs[-1] ** 2).sum(dim=1)).detach()
            print("Iteration: {0} Loss_sim: {1:.3e} loss_mse: {2:.3e} loss_J: {3:.3e} loss_Jvol: {4:.3e} loss_df: {5:.3e} df_mean: {6:.3e} df_max: {7:.3e}".format(
                epoch + 1,
                loss_sim.item(),
                loss_mse.item(),
                loss_J.item(),
                loss_Jvol.item(),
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


def save_sequence_result(savepath, result, fixed_frames=None):
    os.makedirs(savepath, exist_ok=True)
    for i in range(result["dfs"].size(0)):
        df = result["dfs"][i:i + 1]
        warped = result["warped"][i]
        if df.dim() == 5:
            df_np = df.permute(2, 3, 4, 0, 1).detach().cpu().numpy()
        else:
            df_np = df.permute(2, 3, 0, 1).detach().cpu().numpy()
        save_nii(df_np, os.path.join(savepath, "df_t%03d.nii.gz" % (i + 1)))
        save_nii(warped.detach().cpu().numpy(), os.path.join(savepath, "warped_t%03d.nii.gz" % (i + 1)))
        if fixed_frames is not None:
            save_nii(
                np.asarray(fixed_frames[i], dtype=np.float32),
                os.path.join(savepath, "fixed_t%03d.nii.gz" % (i + 1)),
            )


def save_fixed_label_frames(
        savepath,
        labels,
        label_available,
        selected_indices):
    """Save target ground truth alongside fixed MRI only where it exists."""
    for local_index, original_index in enumerate(selected_indices[1:], start=1):
        original_index = int(original_index)
        if (
                original_index >= labels.shape[0]
                or not label_available[original_index]):
            continue
        save_nii(
            labels[original_index].astype(np.int16),
            os.path.join(
                savepath,
                "fixed_label_t%03d.nii.gz" % local_index,
            ),
        )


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
    eroded = ndimage.binary_erosion(mask, structure=np.ones((3,) * mask.ndim), border_value=0)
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


def evaluate_sequence_labels(config, device, result, labels, label_available, selected_indices, savepath,
                             voxel_spacing=None):
    source_original_idx = int(selected_indices[0])
    if source_original_idx >= labels.shape[0] or not label_available[source_original_idx]:
        print("Label evaluation skipped: source frame has no label.")
        return

    warped_labels = warp_label_sequence(device, labels[source_original_idx], result["dfs"])
    save_nii(warped_labels.astype(np.int16), os.path.join(savepath, "warped_labels_sequence.nii.gz"))

    metric_rows = []
    eval_labels = config.eval_labels
    if voxel_spacing is None:
        voxel_spacing = (1.0,) * labels.ndim
    voxel_spacing = tuple(float(v) for v in np.asarray(voxel_spacing).reshape(-1)[:labels.ndim])
    for local_idx, target_original_idx in enumerate(selected_indices[1:]):
        if target_original_idx >= labels.shape[0] or not label_available[target_original_idx]:
            continue
        pred = warped_labels[local_idx]
        target = labels[target_original_idx]
        for label in eval_labels:
            mcd_vox = mean_contour_distance(pred, target, label)
            mcd_mm = mean_contour_distance(pred, target, label, spacing=voxel_spacing)
            metric_rows.append([
                int(target_original_idx),
                int(label),
                dice_score(pred, target, label),
                mcd_vox,
                mcd_mm,
            ])

    if len(metric_rows) > 0:
        metrics = np.asarray(metric_rows, dtype=np.float64)
        np.savetxt(
            os.path.join(savepath, "label_metrics.csv"),
            metrics,
            delimiter=",",
            header="frame_index,label,dice,mcd_vox,mcd_mm",
            comments="",
        )
        print("Label Dice mean: %.4f MCD mean: %.4f mm" % (
            np.nanmean(metrics[:, 2]),
            np.nanmean(metrics[:, 4]),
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
        "voxel_spacing": data["voxel_spacing"].astype(np.float32) if "voxel_spacing" in data else None,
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


def interval_indices(start_idx, stop_idx):
    step = 1 if stop_idx >= start_idx else -1
    return np.arange(start_idx, stop_idx + step, step, dtype=np.int32)


def wrapped_interval_indices(start_idx, stop_idx, sequence_len):
    if stop_idx >= start_idx:
        return np.arange(start_idx, stop_idx + 1, dtype=np.int32)
    return np.concatenate([
        np.arange(start_idx, sequence_len, dtype=np.int32),
        np.arange(0, stop_idx + 1, dtype=np.int32),
    ])


def select_target_index(metadata, config):
    if config.target_frame_index is not None:
        return int(config.target_frame_index)
    if config.target_frame == "ed":
        return metadata_frame_index0(metadata, "ED", config)
    if config.target_frame == "es":
        return metadata_frame_index0(metadata, "ES", config)
    return None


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

    target_idx = select_target_index(metadata, config)
    if target_idx is not None:
        if target_idx < 0 or target_idx >= sequence.shape[0]:
            raise ValueError("Invalid target frame index %s for sequence with %d frames." % (
                target_idx, sequence.shape[0]))
        if target_idx == source_idx:
            raise ValueError("Source and target frame are the same: %d" % source_idx)
        if config.sequence_to_target:
            if config.wrap_to_target:
                selected_indices = wrapped_interval_indices(source_idx, target_idx, sequence.shape[0])
            else:
                selected_indices = interval_indices(source_idx, target_idx)
        else:
            selected_indices = np.asarray([source_idx, target_idx], dtype=np.int32)
    elif config.target_after_source:
        selected_indices = np.arange(source_idx, sequence.shape[0])
    else:
        selected_indices = np.concatenate([[source_idx], np.delete(np.arange(sequence.shape[0]), source_idx)])

    if config.max_target_frames is not None:
        selected_indices = selected_indices[:config.max_target_frames + 1]

    # A cardiac cycle is periodic, but the raw cine normally contains the ED
    # frame only once.  Appending the source index creates an explicit ED
    # observation at the end of the trajectory, so endpoint/cycle losses and
    # recovery metrics are evaluated against the true ED image instead of the
    # last pre-ED cine frame.
    if getattr(config, "close_cycle", False):
        if selected_indices[-1] != source_idx:
            selected_indices = np.concatenate([
                selected_indices,
                np.asarray([source_idx], dtype=np.int32),
            ])

    if selected_indices.size < 2:
        raise ValueError("Need at least one target frame after source frame %d" % source_idx)

    return sequence[selected_indices], source_idx, selected_indices


def process_patient(config, device, patient_path):
    sequence, metadata = load_preprocessed_sequence(patient_path)
    patient_id = metadata["patient_id"]
    sequence, source_idx, selected_indices = select_sequence_window(sequence, metadata, config)
    sequence, resolved_slice_index = resolve_2d_slice(sequence, metadata, config)
    print("---Sequential NODEO for %s---" % patient_id)
    print("Input preprocessed shape:", sequence.shape, "ROI:", metadata["roi_start"], metadata["roi_stop"])
    if resolved_slice_index is not None:
        print("2D registration slice index:", resolved_slice_index)
    print("Source frame index:", source_idx, "selected original frame indices:", selected_indices.tolist())
    t = time.time()
    result = sequence_registration(config, device, sequence)
    runtime = time.time() - t
    patient_savepath = os.path.join(config.savepath, patient_id)
    save_sequence_result(
        patient_savepath,
        result,
        fixed_frames=sequence[1:],
    )
    np.savetxt(os.path.join(patient_savepath, "selected_frame_indices.txt"), selected_indices, fmt="%d")
    if config.per_frame_eval:
        metrics_path = save_per_frame_metrics(config, device, sequence, result, selected_indices, patient_savepath)
        print("---Per-frame metrics saved: %s---" % metrics_path)
    if "labels" in metadata:
        eval_labels_data, eval_voxel_spacing = label_sequence_for_registration(metadata, config, resolved_slice_index)
        save_fixed_label_frames(
            patient_savepath,
            eval_labels_data,
            metadata["label_available"],
            selected_indices,
        )
        evaluate_sequence_labels(
            config,
            device,
            result,
            eval_labels_data,
            metadata["label_available"],
            selected_indices,
            patient_savepath,
            voxel_spacing=eval_voxel_spacing,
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


def main(config):
    device = torch.device(config.device)
    patient_paths = iter_patient_paths(config.sequence_patterns)
    patient_paths = filter_patient_paths(patient_paths, patient_ids=config.patient_ids)
    if config.max_patients is not None:
        patient_paths = patient_paths[:config.max_patients]
    if len(patient_paths) == 0:
        raise FileNotFoundError("No preprocessed sequence files matched: %s" % config.sequence_patterns)

    failed_patients = []
    for patient_path in patient_paths:
        patient_id = patient_id_from_sequence_path(patient_path)
        if config.skip_existing and os.path.exists(os.path.join(config.savepath, patient_id, "selected_frame_indices.txt")):
            print("---Skipping %s: existing result found---" % patient_id)
            continue
        try:
            process_patient(config, device, patient_path)
        except Exception as exc:
            if not config.continue_on_error:
                raise
            failed_patients.append((patient_id, str(exc)))
            print("---Patient %s failed and was skipped: %s---" % (patient_id, exc))

    if failed_patients:
        os.makedirs(config.savepath, exist_ok=True)
        failed_path = os.path.join(config.savepath, "failed_patients.csv")
        with open(failed_path, "w") as f:
            f.write("patient_id,error\n")
            for patient_id, error in failed_patients:
                f.write("%s,%s\n" % (patient_id, error.replace(",", ";")))
        print("---Failed patients saved: %s---" % failed_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--savepath", type=str, default="./result_sequence")
    parser.add_argument("--sequence_patterns", type=str, nargs="+", default=["./preprocessed_sequences/*_sequence.npz"])
    parser.add_argument("--patient_ids", type=str, nargs="+", default=None,
                        help="Run only selected patients, e.g. --patient_ids patient001 patient014.")
    parser.add_argument("--max_patients", type=int, default=None)
    parser.add_argument("--continue_on_error", action="store_true",
                        help="Skip failed patients and write failed_patients.csv instead of stopping the whole batch.")
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip patients whose result directory already contains selected_frame_indices.txt.")
    parser.add_argument("--source_frame", type=str, default="first", choices=["first", "ed", "es"])
    parser.add_argument("--source_frame_index", type=int, default=None)
    parser.add_argument("--target_frame", type=str, default="none", choices=["none", "ed", "es"],
                        help="Optional single target frame. Use --source_frame es --target_frame ed for ACDC paper pairwise ES-to-ED.")
    parser.add_argument("--target_frame_index", type=int, default=None)
    parser.add_argument("--sequence_to_target", action="store_true",
                        help="Use every frame from source to target instead of only the source-target pair.")
    parser.add_argument("--wrap_to_target", action="store_true",
                        help="When --sequence_to_target is set, follow increasing cardiac time and wrap from the last frame to frame 0.")
    parser.add_argument("--info_path", type=str, default=None)
    parser.add_argument("--info_dir", type=str, default=None)
    parser.add_argument("--target_after_source", action="store_true", default=True)
    parser.add_argument("--all_target_frames", action="store_false", dest="target_after_source",
                        help="Use all frames except the source when no explicit --target_frame is provided.")
    parser.add_argument("--max_target_frames", type=int, default=None)
    parser.add_argument("--adaptive_time", action="store_true")
    parser.add_argument("--frame_intervals", type=float, nargs="+", default=None)

    parser.add_argument("--ds", type=int, default=2)
    parser.add_argument("--bs", type=int, default=16)
    parser.add_argument("--network", type=str, default="monai_unet",
                        choices=["conv", "brainnet", "mlp", "monai_unet", "nestedmorph"])
    parser.add_argument("--registration_dim", type=int, default=3, choices=[2, 3],
                        help="Run the NODEO optimizer on a 3D volume or on one 2D slice from the preprocessed 4D ACDC sequence.")
    parser.add_argument("--slice_index", type=int, default=None,
                        help="Z slice for --registration_dim 2. Defaults to the middle LV-labelled slice when labels exist.")
    parser.add_argument("--slice_label", type=int, default=3,
                        help="Label used to auto-pick a 2D slice when --slice_index is omitted; ACDC LV is 3.")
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
    parser.add_argument("--velocity_scale", type=float, default=0.7)
    parser.add_argument("--time_channels", type=int, default=1)
    parser.add_argument("--time_encoding", type=str, default="raw", choices=["raw", "fourier"],
                        help="raw uses t,t^2,... matching v_theta(phi,t); fourier keeps the older t,sin(t),cos(t) encoding.")
    parser.add_argument("--time_condition_scale", type=float, default=0.0,
                        help="Divide t before appending time channels. Use 0 for auto-normalization by the selected sequence duration.")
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
    parser.add_argument("--lambda_Jvol", type=float, default=0.0,
                        help="Optional cardiac volume-preservation regularizer using mean || |J| - 1 ||.")
    parser.add_argument("--lambda_df", type=float, default=0.1)
    parser.add_argument("--lambda_v", type=float, default=0.00005)
    parser.add_argument("--lambda_mse", type=float, default=0.0,
                        help="MSE is optional; default 0 keeps the paper-style 1-NCC similarity objective.")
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
