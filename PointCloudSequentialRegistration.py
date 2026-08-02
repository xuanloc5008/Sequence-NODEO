"""Sequence-specific NODEO registration on point clouds converted from crops.

This is a point-cloud counterpart of SequentialRegistration.py.  It consumes
the same preprocessed ``*_sequence.npz`` files and writes compatible warped
images, dense deformation fields, and propagated label sequences.
"""

import argparse
import csv
import glob
import os
import time

import numpy as np
import torch

from GaussianSplattingCorrection import (
    combine_pointcloud_topology_uncertainty,
    derive_topology_uncertainty,
    estimate_gaussian_scales,
    fuse_uncertain_render,
    gaussian_splat_to_grid,
    label_probability_splat,
    topology_error_score,
)
from PointCloudRegistration import (
    normalized_to_voxel,
    point_trajectory_to_dense_backward_field,
    sequence_pointcloud_registration,
    warp_with_backward_field,
)
from PointCloudTopology import GUDHIPointCloudTopologyTracker, save_topology_tracking
from SequentialRegistration import (
    build_frame_times,
    dice_score,
    filter_patient_paths,
    label_sequence_for_registration,
    load_preprocessed_sequence,
    mean_contour_distance,
    patient_id_from_sequence_path,
    resolve_2d_slice,
    save_fixed_label_frames,
    select_sequence_window,
)
from Utils import save_nii


def save_final_label_propagation_gif(config, patient_savepath):
    """Render final prediction/target/label animation from saved patient outputs."""
    if not config.save_final_gif:
        return None
    propagated_path = os.path.join(patient_savepath, "warped_labels_sequence.nii.gz")
    gaussian_path = os.path.join(patient_savepath, "gaussian_labels_sequence.nii.gz")
    if not os.path.exists(propagated_path) and not os.path.exists(gaussian_path):
        print("---Final label GIF skipped: no propagated label sequence---")
        return None

    from VisualizePointCloud4D import save_pointcloud_4d_visualization

    output = os.path.join(patient_savepath, config.final_gif_name)
    output, frame_count, resolved_slice, predicted_name, label_name = (
        save_pointcloud_4d_visualization(
            result_dir=patient_savepath,
            output=output,
            predicted_source=config.final_gif_predicted_source,
            label_source=config.final_gif_label_source,
            slice_axis=config.final_gif_slice_axis,
            slice_index=config.final_gif_slice_index,
            duration=config.final_gif_duration,
            fps=config.final_gif_fps,
            overlay_alpha=config.final_gif_overlay_alpha,
            contour_only=config.final_gif_label_contours,
        )
    )
    print("---Final label propagation GIF saved: %s---" % output)
    print(
        "---GIF frames: %d | prediction: %s | labels: %s%s---"
        % (
            frame_count,
            predicted_name,
            label_name,
            " | %s slice %d" % (config.final_gif_slice_axis, resolved_slice)
            if resolved_slice is not None else "",
        )
    )
    if config.save_final_pointcloud_gif:
        from VisualizePointCloudSequence4D import save_propagated_pointcloud_animation

        pointcloud_output = os.path.join(
            patient_savepath, config.final_pointcloud_gif_name
        )
        _, pointcloud_frame_count, point_count = save_propagated_pointcloud_animation(
            result_dir=patient_savepath,
            output=pointcloud_output,
            predicted_source=config.final_gif_predicted_source,
            label_source=config.final_gif_label_source,
            num_points=config.final_pointcloud_gif_num_points,
            sampling=config.final_pointcloud_gif_sampling,
            duration=config.final_gif_duration,
            fps=config.final_gif_fps,
            point_size=config.final_pointcloud_gif_point_size,
            point_alpha=config.final_pointcloud_gif_point_alpha,
            elevation=config.final_pointcloud_gif_elevation,
            azimuth=config.final_pointcloud_gif_azimuth,
            overlay_alpha=config.final_gif_overlay_alpha,
            seed=config.seed,
        )
        print("---Point-cloud label propagation GIF saved: %s---" % pointcloud_output)
        print(
            "---Point-cloud GIF frames: %d | points per frame: %d---"
            % (pointcloud_frame_count, point_count)
        )
    return output


def save_pointcloud_sequence_result(
        savepath,
        result,
        sequence,
        selected_indices,
        labels=None,
        label_available=None,
        eval_labels=(1, 2, 3),
        voxel_spacing=None,
        dense_neighbors=3,
        gaussian_correction=True,
        gaussian_sigma_scale=1.25,
        gaussian_neighbors=12,
        topology_uncertainty_dilation=2,
        topology_uncertainty_boundary=2,
        topology_guard=True,
        pointcloud_topology_tracking=True,
        topology_homology_dimensions=(0, 1),
        topology_max_points=256,
        topology_max_edge_length=np.inf,
        topology_min_persistence=0.02,
        topology_drift_scale=0.10,
        topology_boundary_radius=3):
    os.makedirs(savepath, exist_ok=True)
    states = result["states"].numpy()[:, 0]
    source_points = result["source_points"].numpy()[0]
    source_frame = np.asarray(sequence[0], dtype=np.float32)
    shape = source_frame.shape
    propagated = []
    metric_rows = []
    gaussian_metric_rows = []
    gaussian_rendered_frames = []
    corrected_frames = []
    topology_uncertainties = []
    gaussian_probabilities = []
    gaussian_labels = []
    topology_rows = []
    source_label = None
    source_index = int(selected_indices[0])
    if labels is not None and label_available is not None:
        if source_index < labels.shape[0] and label_available[source_index]:
            source_label = labels[source_index]

    dense_fields = []
    warped_frames = []
    canonical_voxel = normalized_to_voxel(source_points, shape)
    source_flat_indices = result["clouds"][0]["flat_indices"]
    source_point_values = source_frame.reshape(-1)[source_flat_indices]
    gaussian_scales = estimate_gaussian_scales(
        canonical_voxel, scale_multiplier=gaussian_sigma_scale
    )
    source_point_labels = None
    if source_label is not None:
        source_point_labels = source_label.reshape(-1)[source_flat_indices]

    pointcloud_topology_scores = np.zeros(states.shape[0], dtype=np.float32)
    if pointcloud_topology_tracking:
        tracker = GUDHIPointCloudTopologyTracker(
            homology_dimensions=topology_homology_dimensions,
            max_points=topology_max_points,
            max_edge_length=topology_max_edge_length,
            min_persistence=topology_min_persistence,
            drift_scale=topology_drift_scale,
        )
        target_clouds = [value.numpy()[0] for value in result["target_points"]]
        topology_tracking = tracker.track(states, target_point_clouds=target_clouds)
        pointcloud_topology_scores = topology_tracking["uncertainty_scores"]
        save_topology_tracking(savepath, topology_tracking)
    for local_index in range(1, states.shape[0]):
        field = point_trajectory_to_dense_backward_field(
            source_points,
            states[local_index],
            shape,
            neighbors=dense_neighbors,
        )
        warped = warp_with_backward_field(source_frame, field, order=1).astype(np.float32)
        dense_fields.append(field)
        warped_frames.append(warped)
        save_nii(field[..., None, :], os.path.join(savepath, "df_t%03d.nii.gz" % local_index))
        save_nii(warped, os.path.join(savepath, "warped_t%03d.nii.gz" % local_index))
        save_nii(
            np.asarray(sequence[local_index], dtype=np.float32),
            os.path.join(savepath, "fixed_t%03d.nii.gz" % local_index),
        )

        if source_label is not None:
            propagated_label = warp_with_backward_field(source_label, field, order=0).round().astype(np.int16)
            propagated.append(propagated_label)
            target_index = int(selected_indices[local_index])
            if target_index < labels.shape[0] and label_available[target_index]:
                target = labels[target_index]
                spacing = (1.0,) * target.ndim if voxel_spacing is None else tuple(
                    float(value) for value in np.asarray(voxel_spacing).reshape(-1)[:target.ndim]
                )
                for label in eval_labels:
                    metric_rows.append([
                        target_index,
                        int(label),
                        dice_score(propagated_label, target, label),
                        mean_contour_distance(
                            propagated_label,
                            target,
                            label,
                            spacing=(1.0,) * target.ndim,
                        ),
                        mean_contour_distance(propagated_label, target, label, spacing=spacing),
                    ])

            if gaussian_correction:
                topology_uncertainty, before_rows = derive_topology_uncertainty(
                    propagated_label,
                    dilation_radius=topology_uncertainty_dilation,
                    boundary_radius=topology_uncertainty_boundary,
                )
                topology_uncertainty = combine_pointcloud_topology_uncertainty(
                    topology_uncertainty,
                    propagated_label,
                    pointcloud_topology_scores[local_index],
                    boundary_radius=topology_boundary_radius,
                )
                deformed_voxel = normalized_to_voxel(states[local_index], shape)
                rendered_image, image_density = gaussian_splat_to_grid(
                    deformed_voxel,
                    source_point_values,
                    shape,
                    scales=gaussian_scales,
                    neighbors=gaussian_neighbors,
                )
                rendered_probs, label_density, label_values = label_probability_splat(
                    deformed_voxel,
                    source_point_labels,
                    shape,
                    labels=(0,) + tuple(int(value) for value in eval_labels),
                    scales=gaussian_scales,
                    neighbors=gaussian_neighbors,
                )
                density = np.minimum(image_density, label_density)
                corrected, final_probabilities, final_labels = fuse_uncertain_render(
                    warped,
                    rendered_image,
                    propagated_label,
                    rendered_probs,
                    label_values,
                    topology_uncertainty,
                    density,
                    topology_guard=topology_guard,
                )
                _, after_rows = derive_topology_uncertainty(
                    final_labels,
                    dilation_radius=topology_uncertainty_dilation,
                    boundary_radius=topology_uncertainty_boundary,
                )
                for phase, rows in (("propagated", before_rows), ("gaussian", after_rows)):
                    for row in rows:
                        output_row = dict(row)
                        output_row.update({
                            "frame_index": target_index,
                            "local_index": local_index,
                            "phase": phase,
                            "topology_error_score": topology_error_score(row),
                        })
                        topology_rows.append(output_row)

                gaussian_rendered_frames.append(rendered_image)
                corrected_frames.append(corrected)
                topology_uncertainties.append(topology_uncertainty)
                gaussian_probabilities.append(final_probabilities)
                gaussian_labels.append(final_labels)
                save_nii(
                    rendered_image,
                    os.path.join(savepath, "gaussian_rendered_t%03d.nii.gz" % local_index),
                )
                save_nii(corrected, os.path.join(savepath, "corrected_t%03d.nii.gz" % local_index))
                save_nii(
                    topology_uncertainty,
                    os.path.join(savepath, "topology_uncertainty_t%03d.nii.gz" % local_index),
                )
                save_nii(
                    final_labels,
                    os.path.join(savepath, "gaussian_label_t%03d.nii.gz" % local_index),
                )

                if target_index < labels.shape[0] and label_available[target_index]:
                    target = labels[target_index]
                    spacing = (1.0,) * target.ndim if voxel_spacing is None else tuple(
                        float(value) for value in np.asarray(voxel_spacing).reshape(-1)[:target.ndim]
                    )
                    for label in eval_labels:
                        gaussian_metric_rows.append([
                            target_index,
                            int(label),
                            dice_score(final_labels, target, label),
                            mean_contour_distance(
                                final_labels, target, label, spacing=(1.0,) * target.ndim
                            ),
                            mean_contour_distance(final_labels, target, label, spacing=spacing),
                        ])

    if propagated:
        propagated = np.stack(propagated, axis=0)
        save_nii(propagated, os.path.join(savepath, "warped_labels_sequence.nii.gz"))
    if metric_rows:
        metrics = np.asarray(metric_rows, dtype=np.float64)
        np.savetxt(
            os.path.join(savepath, "label_metrics.csv"),
            metrics,
            delimiter=",",
            header="frame_index,label,dice,mcd_vox,mcd_mm",
            comments="",
        )
        print("Label Dice mean: %.4f MCD mean: %.4f mm" % (
            np.nanmean(metrics[:, 2]), np.nanmean(metrics[:, 4])
        ))

    if gaussian_labels:
        gaussian_labels = np.stack(gaussian_labels, axis=0)
        gaussian_rendered_frames = np.stack(gaussian_rendered_frames, axis=0)
        corrected_frames = np.stack(corrected_frames, axis=0)
        topology_uncertainties = np.stack(topology_uncertainties, axis=0)
        gaussian_probabilities = np.stack(gaussian_probabilities, axis=0)
        save_nii(gaussian_labels, os.path.join(savepath, "gaussian_labels_sequence.nii.gz"))
        save_nii(corrected_frames, os.path.join(savepath, "corrected_frames_sequence.nii.gz"))
        save_nii(
            topology_uncertainties,
            os.path.join(savepath, "topology_uncertainty_sequence.nii.gz"),
        )
        np.savez_compressed(
            os.path.join(savepath, "gaussian_label_probabilities.npz"),
            probabilities=gaussian_probabilities.astype(np.float32),
            labels=np.asarray((0,) + tuple(int(value) for value in eval_labels), dtype=np.int16),
        )
    if gaussian_metric_rows:
        metrics = np.asarray(gaussian_metric_rows, dtype=np.float64)
        np.savetxt(
            os.path.join(savepath, "gaussian_label_metrics.csv"),
            metrics,
            delimiter=",",
            header="frame_index,label,dice,mcd_vox,mcd_mm",
            comments="",
        )
        print("Gaussian label Dice mean: %.4f MCD mean: %.4f mm" % (
            np.nanmean(metrics[:, 2]), np.nanmean(metrics[:, 4])
        ))
    if topology_rows:
        fieldnames = [
            "frame_index", "local_index", "slice", "phase", "topology_ok",
            "topology_error_score", "rv_betti0", "rv_betti1", "myo_betti0",
            "myo_betti1", "lv_betti0", "lv_betti1", "epi_betti0", "epi_betti1",
        ]
        with open(os.path.join(savepath, "gaussian_topology_metrics.csv"), "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(topology_rows)

    np.savez_compressed(
        os.path.join(savepath, "pointcloud_trajectory.npz"),
        source_points=source_points.astype(np.float32),
        source_features=result["source_features"].numpy()[0].astype(np.float32),
        states=states.astype(np.float32),
        target_points=np.stack([value.numpy()[0] for value in result["target_points"]], axis=0),
        target_features=np.stack([value.numpy()[0] for value in result["target_features"]], axis=0),
        selected_frame_indices=np.asarray(selected_indices, dtype=np.int32),
        spatial_shape=np.asarray(shape, dtype=np.int32),
        voxel_spacing=np.asarray(
            (1.0,) * len(shape) if voxel_spacing is None else voxel_spacing,
            dtype=np.float32,
        )[:len(shape)],
        loss=np.asarray(result["loss"], dtype=np.float32),
    )
    return {
        "dense_fields": dense_fields,
        "warped_frames": warped_frames,
        "propagated_labels": propagated,
        "gaussian_labels": gaussian_labels,
        "corrected_frames": corrected_frames,
        "topology_uncertainty": topology_uncertainties,
    }


def iter_patient_paths(patterns):
    paths = []
    for pattern in patterns:
        paths.extend(glob.glob(pattern))
    return sorted(set(paths))


def process_patient(config, device, patient_path):
    sequence, metadata = load_preprocessed_sequence(patient_path)
    patient_id = metadata["patient_id"]
    sequence, _, selected_indices = select_sequence_window(sequence, metadata, config)
    sequence, slice_index = resolve_2d_slice(sequence, metadata, config)

    labels = None
    label_available = None
    voxel_spacing = None
    source_label = None
    if "labels" in metadata:
        labels, voxel_spacing = label_sequence_for_registration(metadata, config, slice_index)
        label_available = metadata["label_available"]
        source_index = int(selected_indices[0])
        if source_index < labels.shape[0] and label_available[source_index]:
            source_label = labels[source_index]

    config.frame_times = build_frame_times(
        sequence.shape[0],
        adaptive=config.adaptive_time,
        frame_intervals=config.frame_intervals,
    )
    print("---Sequential PointODE registration for %s---" % patient_id)
    print("Cropped sequence shape:", sequence.shape)
    print("Selected original frame indices:", selected_indices.tolist())
    if slice_index is not None:
        print("2D slice index:", slice_index)
    started = time.time()
    result = sequence_pointcloud_registration(
        config,
        device,
        sequence,
        source_labels=source_label,
    )
    if result is None:
        raise RuntimeError("Point-cloud registration did not produce a finite checkpoint.")

    patient_savepath = os.path.join(config.savepath, patient_id)
    save_pointcloud_sequence_result(
        patient_savepath,
        result,
        sequence,
        selected_indices,
        labels=labels,
        label_available=label_available,
        eval_labels=config.eval_labels,
        voxel_spacing=voxel_spacing,
        dense_neighbors=config.dense_interpolation_neighbors,
        gaussian_correction=config.gaussian_correction,
        gaussian_sigma_scale=config.gaussian_sigma_scale,
        gaussian_neighbors=config.gaussian_neighbors,
        topology_uncertainty_dilation=config.topology_uncertainty_dilation,
        topology_uncertainty_boundary=config.topology_uncertainty_boundary,
        topology_guard=config.gaussian_topology_guard,
        pointcloud_topology_tracking=config.pointcloud_topology_tracking,
        topology_homology_dimensions=config.topology_homology_dimensions,
        topology_max_points=config.topology_max_points,
        topology_max_edge_length=config.topology_max_edge_length,
        topology_min_persistence=config.topology_min_persistence,
        topology_drift_scale=config.topology_drift_scale,
        topology_boundary_radius=config.topology_boundary_radius,
    )
    np.savetxt(
        os.path.join(patient_savepath, "selected_frame_indices.txt"),
        selected_indices,
        fmt="%d",
    )
    if labels is not None:
        save_fixed_label_frames(patient_savepath, labels, label_available, selected_indices)
    save_final_label_propagation_gif(config, patient_savepath)
    print("Best loss: %.6f" % result["loss"])
    print("Running time: %.2fs" % (time.time() - started))
    print("---Results saved: %s---" % patient_savepath)


def main(config):
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    paths = filter_patient_paths(
        iter_patient_paths(config.sequence_patterns), patient_ids=config.patient_ids
    )
    if config.max_patients is not None:
        paths = paths[:config.max_patients]
    if not paths:
        raise FileNotFoundError("No preprocessed sequence files matched: %s" % config.sequence_patterns)
    for path in paths:
        patient_id = patient_id_from_sequence_path(path)
        existing = os.path.join(config.savepath, patient_id, "pointcloud_trajectory.npz")
        if config.skip_existing and os.path.exists(existing):
            save_final_label_propagation_gif(config, os.path.dirname(existing))
            print("---Skipping %s: existing point-cloud result found---" % patient_id)
            continue
        process_patient(config, device, path)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--savepath", default="./result_pointcloud_sequence")
    parser.add_argument(
        "--sequence_patterns", nargs="+", default=["./preprocessed_sequences/*_sequence.npz"]
    )
    parser.add_argument("--patient_ids", nargs="+", default=None)
    parser.add_argument("--max_patients", type=int, default=None)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--source_frame", default="first", choices=["first", "ed", "es"])
    parser.add_argument("--source_frame_index", type=int, default=None)
    parser.add_argument("--target_frame", default="none", choices=["none", "ed", "es"])
    parser.add_argument("--target_frame_index", type=int, default=None)
    parser.add_argument("--sequence_to_target", action="store_true")
    parser.add_argument("--wrap_to_target", action="store_true")
    parser.add_argument("--target_after_source", action="store_true", default=True)
    parser.add_argument("--all_target_frames", action="store_false", dest="target_after_source")
    parser.add_argument("--max_target_frames", type=int, default=None)
    parser.add_argument("--info_path", default=None)
    parser.add_argument("--info_dir", default=None)
    parser.add_argument("--adaptive_time", action="store_true")
    parser.add_argument("--frame_intervals", type=float, nargs="+", default=None)

    parser.add_argument("--registration_dim", type=int, default=2, choices=[2, 3])
    parser.add_argument("--slice_index", type=int, default=None)
    parser.add_argument("--slice_label", type=int, default=3)
    parser.add_argument("--num_points", type=int, default=1024)
    parser.add_argument(
        "--point_sampling", default="gradient", choices=["gradient", "uniform", "dense"]
    )
    parser.add_argument(
        "--retain_source_label_points",
        action="store_true",
        help="Force labelled source voxels into the sample. Off by default so registration remains label-free.",
    )
    parser.add_argument("--point_hidden_channels", type=int, default=64)
    parser.add_argument("--point_coarse_channels", type=int, default=96)
    parser.add_argument("--point_coarse_points", type=int, default=256)
    parser.add_argument("--point_neighbors", type=int, default=12)
    parser.add_argument("--point_ode_iterations", type=int, default=4)
    parser.add_argument("--point_bottleneck_ratio", type=int, default=4)
    parser.add_argument("--point_smoothing_passes", type=int, default=1)
    parser.add_argument("--dense_interpolation_neighbors", type=int, default=3)
    parser.add_argument(
        "--no_gaussian_correction", action="store_false", dest="gaussian_correction"
    )
    parser.set_defaults(gaussian_correction=True)
    parser.add_argument("--gaussian_sigma_scale", type=float, default=1.25)
    parser.add_argument("--gaussian_neighbors", type=int, default=12)
    parser.add_argument("--topology_uncertainty_dilation", type=int, default=2)
    parser.add_argument("--topology_uncertainty_boundary", type=int, default=2)
    parser.add_argument(
        "--no_gaussian_topology_guard",
        action="store_false",
        dest="gaussian_topology_guard",
    )
    parser.set_defaults(gaussian_topology_guard=True)
    parser.add_argument(
        "--no_pointcloud_topology_tracking",
        action="store_false",
        dest="pointcloud_topology_tracking",
    )
    parser.set_defaults(pointcloud_topology_tracking=True)
    parser.add_argument("--topology_homology_dimensions", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--topology_max_points", type=int, default=256)
    parser.add_argument("--topology_max_edge_length", type=float, default=float("inf"))
    parser.add_argument("--topology_min_persistence", type=float, default=0.02)
    parser.add_argument("--topology_drift_scale", type=float, default=0.10)
    parser.add_argument("--topology_boundary_radius", type=int, default=3)

    parser.add_argument("--steps_per_interval", type=int, default=4)
    parser.add_argument("--ode_solver", default="Euler", choices=["Euler", "RK", "ERK", "ESRK", "RK4"])
    parser.add_argument("--no_adjoint", action="store_true")
    parser.add_argument("--STEP_SIZE", type=float, default=0.001)
    parser.add_argument("--velocity_scale", type=float, default=0.20)
    parser.add_argument("--epoches", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lambda_feature", type=float, default=0.10)
    parser.add_argument("--lambda_smooth", type=float, default=0.20)
    parser.add_argument("--lambda_rigid", type=float, default=0.05)
    parser.add_argument("--lambda_acceleration", type=float, default=0.05)
    parser.add_argument("--lambda_v", type=float, default=0.0001)
    parser.add_argument("--chamfer_chunk_size", type=int, default=512)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--early_stopping_patience", type=int, default=50)
    parser.add_argument("--early_stopping_delta", type=float, default=1e-6)
    parser.add_argument("--print_every", type=int, default=20)
    parser.add_argument("--eval_labels", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument(
        "--no_final_gif",
        action="store_false",
        dest="save_final_gif",
        help="Disable the automatic final prediction/target/label-propagation GIF.",
    )
    parser.set_defaults(save_final_gif=True)
    parser.add_argument("--final_gif_name", default="final_label_propagation.gif")
    parser.add_argument(
        "--final_gif_predicted_source",
        choices=["auto", "corrected", "warped"],
        default="auto",
    )
    parser.add_argument(
        "--final_gif_label_source",
        choices=["auto", "gaussian", "propagated"],
        default="auto",
    )
    parser.add_argument("--final_gif_slice_axis", choices=["x", "y", "z"], default="z")
    parser.add_argument("--final_gif_slice_index", type=int, default=None)
    parser.add_argument("--final_gif_duration", type=float, default=0.35)
    parser.add_argument("--final_gif_fps", type=float, default=4.0)
    parser.add_argument("--final_gif_overlay_alpha", type=float, default=0.45)
    parser.add_argument("--final_gif_label_contours", action="store_true")
    parser.add_argument(
        "--no_final_pointcloud_gif",
        action="store_false",
        dest="save_final_pointcloud_gif",
        help="Disable the automatic point-cloud-style propagated-label GIF.",
    )
    parser.set_defaults(save_final_pointcloud_gif=True)
    parser.add_argument(
        "--final_pointcloud_gif_name",
        default="final_pointcloud_label_propagation.gif",
    )
    parser.add_argument(
        "--final_pointcloud_gif_sampling",
        choices=["gradient", "uniform", "dense"],
        default="dense",
    )
    parser.add_argument("--final_pointcloud_gif_num_points", type=int, default=0)
    parser.add_argument("--final_pointcloud_gif_point_size", type=float, default=0.45)
    parser.add_argument("--final_pointcloud_gif_point_alpha", type=float, default=0.60)
    parser.add_argument("--final_pointcloud_gif_elevation", type=float, default=24.0)
    parser.add_argument("--final_pointcloud_gif_azimuth", type=float, default=-58.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
