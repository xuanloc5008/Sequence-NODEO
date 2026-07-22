import argparse
import glob
import os
import time

import numpy as np
import torch

from Loss import NCC, magnitude_loss, neg_Jdet_loss, smoothloss_loss
from Network import BrainNet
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

    network = BrainNet(img_sz=im_shape,
                       smoothing_kernel=config.smoothing_kernel,
                       smoothing_win=config.smoothing_win,
                       smoothing_pass=config.smoothing_pass,
                       ds=config.ds,
                       bs=config.bs,
                       time_channels=config.time_channels).to(device)

    ode_train = SequentialNeuralODE(network, steps_per_interval=config.steps_per_interval).to(device)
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
        loss_J = torch.zeros((), dtype=torch.float32, device=device)
        loss_df = torch.zeros((), dtype=torch.float32, device=device)
        warped_frames = []
        dfs = []
        dfs_with_grid = []

        for frame_idx in range(1, sequence.size(0)):
            df = all_phi_voxel[frame_idx] - grid_voxel
            warped, df_with_grid = st(moving, df, return_phi=True)
            loss_sim = loss_sim + loss_NCC(warped, fixed[frame_idx - 1:frame_idx])
            loss_J = loss_J + neg_Jdet_loss(df_with_grid)
            loss_df = loss_df + smoothloss_loss(df)
            warped_frames.append(warped.detach())
            dfs.append(df.detach())
            dfs_with_grid.append(df_with_grid.detach())

        num_targets = sequence.size(0) - 1
        loss_sim = loss_sim / num_targets
        loss_J = config.lambda_J * loss_J / num_targets
        loss_df = config.lambda_df * loss_df / num_targets
        loss_v = config.lambda_v * magnitude_loss(all_v)
        loss = loss_sim + loss_J + loss_df + loss_v

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % config.print_every == 0:
            print("Iteration: {0} Loss_sim: {1:.3e} loss_J: {2:.3e} loss_df: {3:.3e}".format(
                epoch + 1, loss_sim.item(), loss_J.item(), loss_df.item()))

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


def iter_patient_paths(patterns):
    paths = []
    for pattern in patterns:
        paths.extend(glob.glob(pattern))
    return sorted(set(paths))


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
    }
    return sequence, metadata


def main(config):
    device = torch.device(config.device)
    patient_paths = iter_patient_paths(config.sequence_patterns)
    if config.max_patients is not None:
        patient_paths = patient_paths[:config.max_patients]
    if len(patient_paths) == 0:
        raise FileNotFoundError("No preprocessed sequence files matched: %s" % config.sequence_patterns)

    for patient_path in patient_paths:
        sequence, metadata = load_preprocessed_sequence(patient_path)
        patient_id = metadata["patient_id"]
        print("---Sequential NODEO for %s---" % patient_id)
        print("Input preprocessed shape:", sequence.shape, "ROI:", metadata["roi_start"], metadata["roi_stop"])
        t = time.time()
        result = sequence_registration(config, device, sequence)
        runtime = time.time() - t
        patient_savepath = os.path.join(config.savepath, patient_id)
        save_sequence_result(patient_savepath, result)
        if config.gif_dir is not None:
            from VisualizeRegistrationGIF import save_registration_gif
            gif_path = os.path.join(config.gif_dir, "%s_registration.gif" % patient_id)
            save_registration_gif(
                sequence_npz=patient_path,
                result_dir=patient_savepath,
                output=gif_path,
                slice_index=config.gif_slice,
                duration=config.gif_duration,
            )
            print("---GIF Saved: %s---" % gif_path)
        print("Best loss: %.6f" % result["loss"])
        print("Sequential Registration Running Time:", runtime)
        print("---Results Saved: %s---" % patient_savepath)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--savepath", type=str, default="./result_sequence")
    parser.add_argument("--sequence_patterns", type=str, nargs="+", default=["./preprocessed_sequences/*_sequence.npz"])
    parser.add_argument("--max_patients", type=int, default=None)
    parser.add_argument("--adaptive_time", action="store_true")
    parser.add_argument("--frame_intervals", type=float, nargs="+", default=None)

    parser.add_argument("--ds", type=int, default=2)
    parser.add_argument("--bs", type=int, default=16)
    parser.add_argument("--time_channels", type=int, default=2)
    parser.add_argument("--smoothing_kernel", type=str, default="AK")
    parser.add_argument("--smoothing_win", type=int, default=15)
    parser.add_argument("--smoothing_pass", type=int, default=1)

    parser.add_argument("--steps_per_interval", type=int, default=1)
    parser.add_argument("--epoches", type=int, default=300)
    parser.add_argument("--NCC_win", type=int, default=21)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--lambda_J", type=float, default=2.5)
    parser.add_argument("--lambda_df", type=float, default=0.05)
    parser.add_argument("--lambda_v", type=float, default=0.00005)
    parser.add_argument("--print_every", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--gif_dir", type=str, default=None)
    parser.add_argument("--gif_slice", type=int, default=None)
    parser.add_argument("--gif_duration", type=float, default=0.35)

    main(parser.parse_args())
