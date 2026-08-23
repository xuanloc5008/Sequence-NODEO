#!/usr/bin/env python3
"""Patient-specific 4D MYO reconstruction using modified PINC."""

import argparse
import copy
import csv
import os
import random

import nibabel as nib
import numpy as np
from scipy import ndimage
import torch

from ModifiedPINC4D import (
    PINCLossWeights,
    TimeConditionedPINC,
    frame_pinc_loss,
    interpolate_pointode_velocity,
    temporal_physics_loss,
)
from PointCloudRegistration import normalized_grid


def resolve_device(name):
    if name.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is unavailable; using CPU.")
        return torch.device("cpu")
    return torch.device(name)


def mask_surface_points(mask, max_points=8192, seed=0):
    """Convert both MYO boundaries (including voxel caps) to normalized points."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 3:
        raise ValueError("Modified PINC requires 3D masks, got %s" % (mask.shape,))
    structure = ndimage.generate_binary_structure(3, 1)
    eroded = ndimage.binary_erosion(mask, structure=structure, border_value=0)
    boundary = np.logical_and(mask, np.logical_not(eroded))
    coordinates = np.argwhere(boundary).astype(np.float32)
    if coordinates.shape[0] == 0:
        raise ValueError("MYO mask contains no surface voxels")
    if max_points > 0 and coordinates.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        coordinates = coordinates[
            rng.choice(coordinates.shape[0], size=max_points, replace=False)
        ]
    scale = np.maximum(np.asarray(mask.shape, dtype=np.float32) - 1.0, 1.0)
    return coordinates * (2.0 / scale) - 1.0


def load_reconstruction_inputs(sequence_path, result_dir, myo_label=2):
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

    ed_frame = int(np.asarray(sequence["ed_frame_index0"]).item())
    matches = np.flatnonzero(selected == ed_frame)
    if matches.size != 1:
        raise ValueError("Selected PointODE window must contain ED exactly once")
    ed_local_index = int(matches[0])
    if not label_available[ed_frame]:
        raise ValueError("ED ground-truth label is unavailable")
    frame_labels[ed_local_index] = labels[ed_frame]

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
        "ed_local_index": ed_local_index,
        "spatial_shape": tuple(int(value) for value in trajectory["spatial_shape"]),
        "voxel_spacing": np.asarray(trajectory["voxel_spacing"], dtype=np.float32),
        "reference_image": propagated_image,
        "myo_label": int(myo_label),
    }


def estimate_local_sigmas(points, neighbors=50):
    """PINC per-point sigma: distance to the 50th non-self neighbor."""
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=np.float32)
    neighbor_count = min(points.shape[0], int(neighbors) + 1)
    distances, _ = cKDTree(points).query(points, k=neighbor_count)
    if neighbor_count == 1:
        return np.full(points.shape[0], 0.01, dtype=np.float32)
    sigma = np.asarray(distances[..., -1], dtype=np.float32)
    return np.maximum(sigma, 1.0e-6)


def sample_surface_batch_with_sigma(points, sigmas, count, rng):
    if points.shape[0] >= count:
        indices = rng.choice(points.shape[0], size=count, replace=False)
    else:
        indices = rng.choice(points.shape[0], size=count, replace=True)
    return points[indices], sigmas[indices]


def sample_collocation(
        surface_batch, local_sigmas, global_sigma, global_fraction, rng):
    local = surface_batch + rng.normal(
        0.0, 1.0, size=surface_batch.shape
    ).astype(np.float32) * local_sigmas[:, None]
    global_count = max(1, int(round(surface_batch.shape[0] * global_fraction)))
    global_points = rng.uniform(
        -global_sigma, global_sigma, size=(global_count, 3)
    ).astype(np.float32)
    return np.concatenate([local, global_points], axis=0)


def evaluate_sdf_grid(model, shape, frame_times, device, chunk_size=32768):
    points = normalized_grid(shape).astype(np.float32)
    outputs = []
    model.eval()
    with torch.no_grad():
        for time_value in frame_times:
            values = []
            for start in range(0, points.shape[0], chunk_size):
                xyz = torch.from_numpy(points[start:start + chunk_size]).to(device)
                time_column = torch.full(
                    (xyz.shape[0], 1),
                    float(time_value),
                    dtype=xyz.dtype,
                    device=device,
                )
                values.append(
                    model(
                        torch.cat([xyz, time_column], dim=-1),
                        return_grad=False,
                        return_auggrad=False,
                    )["SDF_pred"].cpu().numpy()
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
        sdf_sequence,
        history,
        physics,
        save_meshes=True):
    os.makedirs(output_dir, exist_ok=True)
    corrected_myo = sdf_sequence > 0.0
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
        os.path.join(output_dir, "pinc_sdf_sequence.npz"),
        sdf=sdf_sequence,
        frame_times=inputs["frame_times"],
        selected_frame_indices=inputs["selected_indices"],
    )
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "frame_times": inputs["frame_times"],
            "spatial_shape": inputs["spatial_shape"],
        },
        os.path.join(output_dir, "pinc_4d_checkpoint.pt"),
    )

    with open(os.path.join(output_dir, "training_history.csv"), "w", newline="") as stream:
        fieldnames = list(history[0].keys())
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)

    volumes = physics["volumes"].detach().cpu().numpy()
    fluxes = physics["fluxes"].detach().cpu().numpy()
    continuity = physics["continuity_residual"].detach().cpu().numpy()
    flux_residual = physics["flux_residual"].detach().cpu().numpy()
    with open(os.path.join(output_dir, "conservation_flux_metrics.csv"), "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "local_frame", "original_frame", "time", "volume", "flux",
            "continuity_residual_to_next", "flux_residual_to_next",
        ])
        for frame_index in range(len(volumes)):
            writer.writerow([
                frame_index,
                int(inputs["selected_indices"][frame_index]),
                float(inputs["frame_times"][frame_index]),
                float(volumes[frame_index]),
                float(fluxes[frame_index]),
                "" if frame_index == len(continuity) else float(continuity[frame_index]),
                "" if frame_index == len(flux_residual) else float(flux_residual[frame_index]),
            ])

    if save_meshes:
        from skimage.measure import marching_cubes

        mesh_dir = os.path.join(output_dir, "meshes")
        os.makedirs(mesh_dir, exist_ok=True)
        spacing = tuple(float(value) for value in inputs["voxel_spacing"][:3])
        for frame_index, sdf in enumerate(sdf_sequence):
            if float(sdf.min()) > 0.0 or float(sdf.max()) < 0.0:
                print("Frame %d has no zero crossing; mesh skipped." % frame_index)
                continue
            vertices, faces, _, _ = marching_cubes(sdf, level=0.0, spacing=spacing)
            save_ply(
                os.path.join(mesh_dir, "myo_t%03d.ply" % frame_index),
                vertices,
                faces,
            )


def train(config):
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = resolve_device(config.device)
    inputs = load_reconstruction_inputs(
        config.sequence_npz, config.result_dir, myo_label=config.myo_label
    )
    if tuple(inputs["frame_labels"].shape[1:]) != inputs["spatial_shape"]:
        raise ValueError("Propagated mask and trajectory spatial shapes disagree")

    surface_clouds = []
    for frame_index, labels in enumerate(inputs["frame_labels"]):
        surface_clouds.append(mask_surface_points(
            labels == config.myo_label,
            max_points=config.max_surface_points,
            seed=config.seed + frame_index,
        ))
    local_sigma_clouds = [
        estimate_local_sigmas(points, neighbors=config.local_neighbors)
        for points in surface_clouds
    ]
    # The ED entry above is the actual ED GT mask; other entries are propagated.
    print(
        "Frames: %d | ED local index: %d | surface points: %s"
        % (
            len(surface_clouds),
            inputs["ed_local_index"],
            [len(points) for points in surface_clouds],
        )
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

    model = TimeConditionedPINC(
        hidden_dims=tuple(config.hidden_dims),
        skip_in=tuple(config.skip_in),
        radius_init=config.radius_init,
        beta=config.beta,
        p=config.p,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    pinc_weights = PINCLossWeights(
        gradient=config.lambda_gradient,
        auxiliary_matching=config.lambda_auxiliary_matching,
        curl=config.lambda_curl,
        area=config.lambda_area,
    )

    best_loss = None
    best_state = None
    stale_epochs = 0
    history = []
    os.makedirs(config.output_dir, exist_ok=True)
    checkpoint_dir = os.path.join(config.output_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    for epoch in range(1, config.epochs + 1):
        learning_rate = max(
            config.lr * (config.lr_factor ** (epoch // config.lr_interval)),
            config.min_lr,
        )
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = learning_rate
        model.train()
        frame_losses = []
        component_sums = {
            "surface": 0.0,
            "gradient": 0.0,
            "auxiliary_matching": 0.0,
            "curl": 0.0,
            "area": 0.0,
        }
        for frame_index, surface_cloud in enumerate(surface_clouds):
            surface_batch, local_sigma_batch = sample_surface_batch_with_sigma(
                surface_cloud,
                local_sigma_clouds[frame_index],
                config.surface_batch,
                rng,
            )
            collocation = sample_collocation(
                surface_batch,
                local_sigma_batch,
                config.global_sigma,
                config.global_fraction,
                rng,
            )
            frame_loss = frame_pinc_loss(
                model,
                torch.from_numpy(surface_batch).to(device),
                torch.from_numpy(collocation).to(device),
                inputs["frame_times"][frame_index],
                weights=pinc_weights,
                epsilon=config.epsilon,
            )
            frame_losses.append(frame_loss["total"])
            for name in component_sums:
                component_sums[name] += float(frame_loss[name].detach())
        pinc_loss = torch.stack(frame_losses).mean()
        physics = temporal_physics_loss(
            model,
            quadrature_tensor,
            inputs["frame_times"],
            velocity_tensor,
            ed_index=inputs["ed_local_index"],
            epsilon=config.epsilon,
            eta=config.eta,
        )
        total = (
            pinc_loss
            + config.lambda_advection * physics["advection"]
            + config.lambda_conservation_flux * physics["conservation_flux"]
        )
        if not torch.isfinite(total):
            raise RuntimeError("Modified PINC produced a non-finite loss")
        optimizer.zero_grad()
        total.backward()
        if config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        frame_count = float(len(surface_clouds))
        row = {
            "epoch": epoch,
            "total": float(total.detach()),
            "pinc": float(pinc_loss.detach()),
            "advection": float(physics["advection"].detach()),
            "conservation_flux": float(physics["conservation_flux"].detach()),
            "learning_rate": learning_rate,
        }
        row.update({name: value / frame_count for name, value in component_sums.items()})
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
                "Epoch %d total=%.6g PINC=%.6g adv=%.6g CF=%.6g lr=%.6g"
                % (
                    epoch,
                    row["total"],
                    row["pinc"],
                    row["advection"],
                    row["conservation_flux"],
                    learning_rate,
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
                os.path.join(checkpoint_dir, "pinc_epoch_%06d.pt" % epoch),
            )
            torch.save(checkpoint, os.path.join(checkpoint_dir, "latest.pt"))
        if config.early_stopping_patience > 0 and stale_epochs >= config.early_stopping_patience:
            print("Early stopping at epoch %d." % epoch)
            break

    if config.restore_best and best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    final_physics = temporal_physics_loss(
        model,
        quadrature_tensor,
        inputs["frame_times"],
        velocity_tensor,
        ed_index=inputs["ed_local_index"],
        epsilon=config.epsilon,
        eta=config.eta,
    )
    sdf_sequence = evaluate_sdf_grid(
        model,
        inputs["spatial_shape"],
        inputs["frame_times"],
        device,
        chunk_size=config.inference_chunk_size,
    )
    save_outputs(
        config.output_dir,
        model,
        inputs,
        sdf_sequence,
        history,
        final_physics,
        save_meshes=not config.no_meshes,
    )
    print("Best loss: %.6g" % best_loss)
    print("Corrected 4D MYO saved to:", config.output_dir)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Modified time-conditioned PINC reconstruction of propagated MYO"
    )
    parser.add_argument("--sequence_npz", required=True)
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--myo_label", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=100000)
    parser.add_argument("--surface_batch", type=int, default=16384)
    parser.add_argument("--max_surface_points", type=int, default=0)
    parser.add_argument("--physics_points", type=int, default=4096)
    parser.add_argument("--hidden_dims", type=int, nargs="+", default=[512] * 8)
    parser.add_argument("--skip_in", type=int, nargs="+", default=[4])
    parser.add_argument("--radius_init", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=100.0)
    parser.add_argument("--p", type=float, default=float("inf"))
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--local_neighbors", type=int, default=50)
    parser.add_argument("--global_sigma", type=float, default=1.1)
    parser.add_argument("--global_fraction", type=float, default=0.125)
    parser.add_argument("--lambda_gradient", type=float, default=0.1)
    parser.add_argument("--lambda_auxiliary_matching", type=float, default=0.0001)
    parser.add_argument("--lambda_curl", type=float, default=0.0005)
    parser.add_argument("--lambda_area", type=float, default=0.1)
    parser.add_argument("--lambda_advection", type=float, default=1.0)
    parser.add_argument("--lambda_conservation_flux", type=float, default=1.0)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--velocity_neighbors", type=int, default=8)
    parser.add_argument("--max_velocity_support", type=int, default=16384)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr_interval", type=int, default=2000)
    parser.add_argument("--lr_factor", type=float, default=0.99)
    parser.add_argument("--min_lr", type=float, default=5.0e-6)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--grad_clip", type=float, default=0.0)
    parser.add_argument("--early_stopping_patience", type=int, default=0)
    parser.add_argument("--early_stopping_delta", type=float, default=1.0e-7)
    parser.add_argument("--restore_best", action="store_true")
    parser.add_argument("--checkpoint_frequency", type=int, default=1000)
    parser.add_argument("--print_every", type=int, default=1000)
    parser.add_argument("--inference_chunk_size", type=int, default=32768)
    parser.add_argument("--no_meshes", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda:0")
    return parser


if __name__ == "__main__":
    train(build_parser().parse_args())
