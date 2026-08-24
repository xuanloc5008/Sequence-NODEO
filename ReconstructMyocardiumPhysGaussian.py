#!/usr/bin/env python3
"""Correct propagated 4D MYO with patient-specific material Gaussians."""

import argparse
import copy
import csv
import os
import random
import time

import nibabel as nib
import numpy as np
from scipy import ndimage
import torch

from PhysGaussianMyocardium import (
    DynamicMyocardiumGaussians,
    gaussian_advection_loss,
    gaussian_conservation_flux_loss,
    initialize_material_gaussians,
    interpolate_pointode_velocity,
    normalized_coordinates,
    reconstruction_loss,
)
from PointCloudRegistration import normalized_grid


def resolve_device(name):
    if name.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is unavailable; using CPU.")
        return torch.device("cpu")
    return torch.device(name)


def load_reconstruction_inputs(sequence_path, result_dir, myo_label=2):
    """Load one PointODE temporal branch and replace available frames by GT."""
    trajectory_path = os.path.join(result_dir, "pointcloud_trajectory.npz")
    propagated_path = os.path.join(result_dir, "warped_labels_sequence.nii.gz")
    if not os.path.isfile(trajectory_path):
        raise FileNotFoundError(trajectory_path)
    if not os.path.isfile(propagated_path):
        raise FileNotFoundError(propagated_path)

    with np.load(trajectory_path, allow_pickle=False) as data:
        trajectory = {key: np.asarray(data[key]) for key in data.files}
    with np.load(sequence_path, allow_pickle=False) as data:
        sequence = {key: np.asarray(data[key]) for key in data.files}
    if "labels" not in sequence or "ed_frame_index0" not in sequence:
        raise ValueError("sequence NPZ must contain labels and ed_frame_index0")

    states = np.asarray(trajectory["states"], dtype=np.float32)
    selected = np.asarray(trajectory["selected_frame_indices"], dtype=np.int32)
    propagated_image = nib.load(propagated_path)
    propagated = np.rint(propagated_image.get_fdata()).astype(np.int16)
    if propagated.shape[0] != states.shape[0] - 1:
        raise ValueError(
            "Expected T-1 propagated masks for T states; got %d and %d"
            % (propagated.shape[0], states.shape[0])
        )
    if selected.shape[0] != states.shape[0]:
        raise ValueError("selected_frame_indices and states disagree on T")

    source_index = int(selected[0])
    labels = np.asarray(sequence["labels"], dtype=np.int16)
    label_available = np.asarray(
        sequence.get("label_available", np.ones(labels.shape[0], dtype=bool)),
        dtype=bool,
    )
    if source_index >= labels.shape[0] or not label_available[source_index]:
        raise ValueError("The selected source frame must have an anchor label")
    frame_labels = np.concatenate([labels[source_index:source_index + 1], propagated])
    ground_truth_local = np.zeros(states.shape[0], dtype=bool)
    for local_index, original_index in enumerate(selected):
        if 0 <= original_index < labels.shape[0] and label_available[original_index]:
            frame_labels[local_index] = labels[original_index]
            ground_truth_local[local_index] = True

    ed_frame = int(np.asarray(sequence["ed_frame_index0"]).item())
    matches = np.flatnonzero(selected == ed_frame)
    if matches.size != 1:
        raise ValueError("Selected PointODE window must contain ED exactly once")
    ed_local_index = int(matches[0])
    if not ground_truth_local[ed_local_index]:
        raise ValueError("ED ground-truth label is unavailable")

    frame_times = np.asarray(
        trajectory.get("frame_times", np.arange(states.shape[0])), dtype=np.float32
    )
    if np.any(np.diff(frame_times) <= 0):
        raise ValueError("PointODE frame_times must be strictly increasing")
    return {
        "states": states,
        "selected_indices": selected,
        "frame_times": frame_times,
        "frame_labels": frame_labels,
        "ground_truth_local": ground_truth_local,
        "ed_local_index": ed_local_index,
        "spatial_shape": tuple(int(value) for value in trajectory["spatial_shape"]),
        "voxel_spacing": np.asarray(trajectory["voxel_spacing"], dtype=np.float32),
        "source_sample_labels": trajectory.get("source_sample_labels"),
        "reference_image": propagated_image,
        "myo_label": int(myo_label),
    }


def sample_mask_observations(
        mask,
        count,
        rng,
        hard_negative_fraction=0.75,
        boundary_band_voxels=3):
    """Sample foreground plus hard negatives around both MYO boundaries."""
    mask = np.asarray(mask, dtype=bool)
    positive = np.argwhere(mask)
    negative = np.argwhere(~mask)
    if positive.shape[0] == 0 or negative.shape[0] == 0:
        raise ValueError("MYO observation must contain foreground and background")
    positive_count = max(1, int(count) // 2)
    negative_count = max(1, int(count) - positive_count)
    positive_indices = rng.choice(
        positive.shape[0], size=positive_count,
        replace=positive.shape[0] < positive_count,
    )
    boundary_band = np.logical_and(
        ndimage.binary_dilation(mask, iterations=int(boundary_band_voxels)),
        ~mask,
    )
    hard_negative = np.argwhere(boundary_band)
    hard_count = min(
        negative_count,
        int(round(negative_count * float(hard_negative_fraction))),
    ) if hard_negative.shape[0] else 0
    global_count = negative_count - hard_count
    negative_parts = []
    if hard_count:
        hard_indices = rng.choice(
            hard_negative.shape[0], size=hard_count,
            replace=hard_negative.shape[0] < hard_count,
        )
        negative_parts.append(hard_negative[hard_indices])
    if global_count:
        global_indices = rng.choice(
            negative.shape[0], size=global_count,
            replace=negative.shape[0] < global_count,
        )
        negative_parts.append(negative[global_indices])
    sampled_negative = np.concatenate(negative_parts, axis=0)
    coordinates = np.concatenate(
        [positive[positive_indices], sampled_negative], axis=0
    )
    targets = np.concatenate([
        np.ones(positive_count, dtype=np.float32),
        np.zeros(negative_count, dtype=np.float32),
    ])
    order = rng.permutation(coordinates.shape[0])
    return (
        normalized_coordinates(coordinates[order], mask.shape).astype(np.float32),
        targets[order],
    )


def evaluate_density_grid(
        model, shape, device, point_chunk=8192, gaussian_chunk=256):
    points = normalized_grid(shape).astype(np.float32)
    outputs = []
    model.eval()
    with torch.no_grad():
        for frame_index in range(model.frame_count):
            values = []
            for start in range(0, points.shape[0], int(point_chunk)):
                xyz = torch.from_numpy(points[start:start + int(point_chunk)]).to(device)
                values.append(
                    model.density(
                        xyz, frame_index, gaussian_chunk=gaussian_chunk
                    ).cpu().numpy()
                )
            outputs.append(np.concatenate(values).reshape(shape))
    return np.stack(outputs).astype(np.float32)


def save_ply(path, vertices, faces):
    with open(path, "w", encoding="utf-8") as stream:
        stream.write("ply\nformat ascii 1.0\n")
        stream.write("element vertex %d\n" % len(vertices))
        stream.write("property float x\nproperty float y\nproperty float z\n")
        stream.write("element face %d\n" % len(faces))
        stream.write("property list uchar int vertex_indices\nend_header\n")
        for vertex in vertices:
            stream.write("%.7g %.7g %.7g\n" % tuple(vertex))
        for face in faces:
            stream.write("3 %d %d %d\n" % tuple(face))


def save_outputs(
        output_dir,
        model,
        inputs,
        density_sequence,
        density_threshold,
        history,
        physics,
        config,
        save_meshes=True):
    os.makedirs(output_dir, exist_ok=True)
    corrected_myo = density_sequence > float(density_threshold)
    # Ground-truth anchors are never replaced by an approximate Gaussian render.
    corrected_myo[inputs["ground_truth_local"]] = (
        inputs["frame_labels"][inputs["ground_truth_local"]]
        == inputs["myo_label"]
    )
    corrected_labels = np.asarray(inputs["frame_labels"], dtype=np.int16).copy()
    corrected_labels[corrected_labels == inputs["myo_label"]] = 0
    corrected_labels[corrected_myo] = inputs["myo_label"]

    reference = inputs["reference_image"]
    nib.save(
        nib.Nifti1Image(corrected_myo.astype(np.uint8), reference.affine),
        os.path.join(output_dir, "corrected_myo_sequence.nii.gz"),
    )
    nib.save(
        nib.Nifti1Image(corrected_labels, reference.affine),
        os.path.join(output_dir, "corrected_labels_sequence.nii.gz"),
    )
    np.savez_compressed(
        os.path.join(output_dir, "gaussian_density_sequence.npz"),
        density=density_sequence,
        density_threshold=np.float32(density_threshold),
        frame_times=inputs["frame_times"],
        selected_frame_indices=inputs["selected_indices"],
    )
    with torch.no_grad():
        centers = model.centers().cpu().numpy()
        covariances = model.covariances().cpu().numpy()
        opacities = model.opacities().cpu().numpy()
    np.savez_compressed(
        os.path.join(output_dir, "material_gaussians_4d.npz"),
        centers=centers,
        covariances=covariances,
        opacities=opacities,
        frame_times=inputs["frame_times"],
        selected_frame_indices=inputs["selected_indices"],
    )
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "frame_times": inputs["frame_times"],
            "spatial_shape": inputs["spatial_shape"],
            "config": vars(config),
        },
        os.path.join(output_dir, "physgaussian_myocardium_checkpoint.pt"),
    )

    if history:
        with open(
                os.path.join(output_dir, "training_history.csv"),
                "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    volumes = physics["volumes"].detach().cpu().numpy()
    fluxes = physics["fluxes"].detach().cpu().numpy()
    continuity = physics["continuity_residual"].detach().cpu().numpy()
    flux_residual = physics["flux_residual"].detach().cpu().numpy()
    anchor_volume_residual = (
        physics["anchor_volume_residual"].detach().cpu().numpy()
    )
    with open(
            os.path.join(output_dir, "conservation_flux_metrics.csv"),
            "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "local_frame", "original_frame", "time", "volume", "flux",
            "anchor_volume_residual", "continuity_residual_to_next",
            "flux_residual_to_next",
        ])
        for frame_index in range(len(volumes)):
            writer.writerow([
                frame_index,
                int(inputs["selected_indices"][frame_index]),
                float(inputs["frame_times"][frame_index]),
                float(volumes[frame_index]),
                float(fluxes[frame_index]),
                float(anchor_volume_residual[frame_index]),
                "" if frame_index == len(continuity) else float(continuity[frame_index]),
                "" if frame_index == len(flux_residual) else float(flux_residual[frame_index]),
            ])

    with open(
            os.path.join(output_dir, "reconstruction_metrics.csv"),
            "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "local_frame", "original_frame", "target_voxels",
            "reconstructed_voxels", "voxel_ratio", "dice_to_input",
        ])
        voxel_ratios = []
        dice_scores = []
        for frame_index, reconstructed in enumerate(corrected_myo):
            target = inputs["frame_labels"][frame_index] == inputs["myo_label"]
            intersection = int(np.logical_and(reconstructed, target).sum())
            target_count = int(target.sum())
            reconstructed_count = int(reconstructed.sum())
            denominator = target_count + reconstructed_count
            dice = 1.0 if denominator == 0 else 2.0 * intersection / denominator
            voxel_ratio = reconstructed_count / max(target_count, 1)
            voxel_ratios.append(voxel_ratio)
            dice_scores.append(dice)
            writer.writerow([
                frame_index,
                int(inputs["selected_indices"][frame_index]),
                target_count,
                reconstructed_count,
                voxel_ratio,
                dice,
            ])
    print(
        "Full-volume validation: mean Dice=%.4f | voxel ratio=%.4f..%.4f"
        % (np.mean(dice_scores), np.min(voxel_ratios), np.max(voxel_ratios))
    )

    if save_meshes:
        from skimage.measure import marching_cubes

        mesh_dir = os.path.join(output_dir, "meshes")
        os.makedirs(mesh_dir, exist_ok=True)
        spacing = tuple(float(value) for value in inputs["voxel_spacing"][:3])
        for frame_index, density in enumerate(density_sequence):
            if (
                    float(density.min()) > density_threshold
                    or float(density.max()) < density_threshold):
                print("Frame %d has no Gaussian level crossing; mesh skipped." % frame_index)
                continue
            vertices, faces, _, _ = marching_cubes(
                density, level=density_threshold, spacing=spacing
            )
            save_ply(
                os.path.join(mesh_dir, "myo_t%03d.ply" % frame_index),
                vertices,
                faces,
            )


def train(config):
    if config.epochs <= 0:
        raise ValueError("epochs must be positive")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = resolve_device(config.device)
    inputs = load_reconstruction_inputs(
        config.sequence_npz, config.result_dir, myo_label=config.myo_label
    )
    if tuple(inputs["frame_labels"].shape[1:]) != inputs["spatial_shape"]:
        raise ValueError("Propagated mask and trajectory spatial shapes disagree")

    ed_mask = (
        inputs["frame_labels"][inputs["ed_local_index"]] == config.myo_label
    )
    baseline_centers, baseline_covariances = initialize_material_gaussians(
        ed_mask,
        inputs["states"],
        inputs["ed_local_index"],
        num_gaussians=config.num_gaussians,
        source_sample_labels=inputs["source_sample_labels"],
        myo_label=config.myo_label,
        scale_voxels=config.scale_voxels,
        neighbors=config.deformation_neighbors,
        deformation_regularization=config.deformation_regularization,
        minimum_stretch=config.minimum_stretch,
        maximum_stretch=config.maximum_stretch,
        seed=config.seed,
    )
    model = DynamicMyocardiumGaussians(
        baseline_centers,
        baseline_covariances,
        anchor_index=inputs["ed_local_index"],
        max_center_offset=config.max_center_offset,
        max_log_scale=config.max_log_scale,
    ).to(device)
    print(
        "Frames: %d | ED local index: %d | material Gaussians: %d"
        % (model.frame_count, inputs["ed_local_index"], model.gaussian_count)
    )

    rng = np.random.default_rng(config.seed)
    quadrature_points = rng.uniform(
        -1.0, 1.0, size=(config.physics_points, 3)
    ).astype(np.float32)
    fixed_velocity = interpolate_pointode_velocity(
        inputs["states"],
        inputs["frame_times"],
        quadrature_points,
        neighbors=config.velocity_neighbors,
        max_support_points=config.max_velocity_support,
    )
    quadrature_tensor = torch.from_numpy(quadrature_points).to(device)
    velocity_tensor = torch.from_numpy(fixed_velocity).to(device)
    target_masks = inputs["frame_labels"] == config.myo_label
    frame_weights = np.where(
        inputs["ground_truth_local"], config.ground_truth_weight, 1.0
    ).astype(np.float32)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    best_loss = None
    best_state = None
    stale_epochs = 0
    history = []
    os.makedirs(config.output_dir, exist_ok=True)
    checkpoint_dir = os.path.join(config.output_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    started = time.monotonic()
    stop_reason = "epoch limit"
    for epoch in range(1, config.epochs + 1):
        learning_rate = max(
            config.lr * (config.lr_factor ** (epoch // config.lr_interval)),
            config.min_lr,
        )
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = learning_rate

        points_by_frame = []
        targets_by_frame = []
        for mask in target_masks:
            points, targets = sample_mask_observations(
                mask,
                config.reconstruction_points,
                rng,
                hard_negative_fraction=config.hard_negative_fraction,
                boundary_band_voxels=config.boundary_band_voxels,
            )
            points_by_frame.append(torch.from_numpy(points).to(device))
            targets_by_frame.append(torch.from_numpy(targets).to(device))

        optimizer.zero_grad(set_to_none=True)
        reconstruction = reconstruction_loss(
            model,
            points_by_frame,
            targets_by_frame,
            density_threshold=config.density_threshold,
            temperature=config.temperature,
            gaussian_chunk=config.gaussian_chunk,
            frame_weights=frame_weights,
        )
        advection = gaussian_advection_loss(
            model,
            inputs["frame_times"],
            covariance_weight=config.covariance_advection_weight,
        )
        physics = gaussian_conservation_flux_loss(
            model,
            quadrature_tensor,
            velocity_tensor,
            inputs["frame_times"],
            anchor_index=inputs["ed_local_index"],
            density_threshold=config.density_threshold,
            temperature=config.temperature,
            eta=config.eta,
            anchor_volume_weight=config.anchor_volume_weight,
            gaussian_chunk=config.gaussian_chunk,
        )
        total = (
            config.lambda_reconstruction * reconstruction["total"]
            + config.lambda_advection * advection["total"]
            + config.lambda_conservation_flux * physics["total"]
        )
        if not torch.isfinite(total):
            raise RuntimeError("PhysGaussian reconstruction produced a non-finite loss")
        total.backward()
        if config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        elapsed_minutes = (time.monotonic() - started) / 60.0
        row = {
            "epoch": epoch,
            "total": float(total.detach()),
            "reconstruction": float(reconstruction["total"].detach()),
            "bce": float(reconstruction["bce"].detach()),
            "dice_loss": float(reconstruction["dice"].detach()),
            "advection": float(advection["total"].detach()),
            "center_advection": float(advection["center"].detach()),
            "covariance_advection": float(advection["covariance"].detach()),
            "conservation_flux": float(physics["total"].detach()),
            "learning_rate": learning_rate,
            "elapsed_minutes": elapsed_minutes,
        }
        history.append(row)
        current = row["total"]
        if best_loss is None or current < best_loss - config.early_stopping_delta:
            best_loss = current
            stale_epochs = 0
            if config.restore_best:
                best_state = copy.deepcopy(model.state_dict())
        else:
            stale_epochs += 1
        if epoch == 1 or epoch % config.print_every == 0:
            print(
                "Epoch %d total=%.6g recon=%.6g adv=%.6g CF=%.6g time=%.2f min"
                % (
                    epoch, row["total"], row["reconstruction"],
                    row["advection"], row["conservation_flux"], elapsed_minutes,
                )
            )
        if config.checkpoint_frequency > 0 and epoch % config.checkpoint_frequency == 0:
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            }
            torch.save(
                checkpoint,
                os.path.join(
                    checkpoint_dir, "physgaussian_epoch_%06d.pt" % epoch
                ),
            )
            torch.save(checkpoint, os.path.join(checkpoint_dir, "latest.pt"))
        if (
                config.early_stopping_patience > 0
                and stale_epochs >= config.early_stopping_patience):
            stop_reason = "early stopping"
            break
        if config.max_runtime_minutes > 0 and elapsed_minutes >= config.max_runtime_minutes:
            stop_reason = "runtime limit"
            break

    print("Stopped after epoch %d (%s)." % (history[-1]["epoch"], stop_reason))
    if config.restore_best and best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        final_physics = gaussian_conservation_flux_loss(
            model,
            quadrature_tensor,
            velocity_tensor,
            inputs["frame_times"],
            anchor_index=inputs["ed_local_index"],
            density_threshold=config.density_threshold,
            temperature=config.temperature,
            eta=config.eta,
            anchor_volume_weight=config.anchor_volume_weight,
            gaussian_chunk=config.gaussian_chunk,
        )
    density_sequence = evaluate_density_grid(
        model,
        inputs["spatial_shape"],
        device,
        point_chunk=config.inference_point_chunk,
        gaussian_chunk=config.gaussian_chunk,
    )
    save_outputs(
        config.output_dir,
        model,
        inputs,
        density_sequence,
        config.density_threshold,
        history,
        final_physics,
        config,
        save_meshes=not config.no_meshes,
    )
    print("Best sampled loss: %.6g" % best_loss)
    print("Corrected 4D MYO saved to:", config.output_dir)


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Patient-specific PhysGaussian-inspired reconstruction of propagated MYO"
        )
    )
    parser.add_argument("--sequence_npz", required=True)
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--myo_label", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--max_runtime_minutes", type=float, default=60.0)
    parser.add_argument("--num_gaussians", type=int, default=1024)
    parser.add_argument("--reconstruction_points", type=int, default=4096)
    parser.add_argument("--physics_points", type=int, default=2048)
    parser.add_argument("--gaussian_chunk", type=int, default=256)
    parser.add_argument("--inference_point_chunk", type=int, default=8192)
    parser.add_argument("--scale_voxels", type=float, default=0.9)
    parser.add_argument("--deformation_neighbors", type=int, default=12)
    parser.add_argument("--deformation_regularization", type=float, default=0.25)
    parser.add_argument("--minimum_stretch", type=float, default=0.65)
    parser.add_argument("--maximum_stretch", type=float, default=1.5)
    parser.add_argument("--velocity_neighbors", type=int, default=8)
    parser.add_argument("--max_velocity_support", type=int, default=16384)
    parser.add_argument("--max_center_offset", type=float, default=0.25)
    parser.add_argument("--max_log_scale", type=float, default=0.7)
    parser.add_argument("--density_threshold", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--ground_truth_weight", type=float, default=2.0)
    parser.add_argument("--hard_negative_fraction", type=float, default=0.75)
    parser.add_argument("--boundary_band_voxels", type=int, default=3)
    parser.add_argument("--lambda_reconstruction", type=float, default=1.0)
    parser.add_argument("--lambda_advection", type=float, default=1.0)
    parser.add_argument("--lambda_conservation_flux", type=float, default=1.0)
    parser.add_argument("--covariance_advection_weight", type=float, default=0.1)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--anchor_volume_weight", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--lr_interval", type=int, default=500)
    parser.add_argument("--lr_factor", type=float, default=0.9)
    parser.add_argument("--min_lr", type=float, default=1.0e-5)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--early_stopping_patience", type=int, default=0)
    parser.add_argument("--early_stopping_delta", type=float, default=1.0e-6)
    parser.add_argument("--restore_best", action="store_true")
    parser.add_argument("--checkpoint_frequency", type=int, default=500)
    parser.add_argument("--print_every", type=int, default=50)
    parser.add_argument("--no_meshes", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda:0")
    return parser


if __name__ == "__main__":
    train(build_parser().parse_args())
