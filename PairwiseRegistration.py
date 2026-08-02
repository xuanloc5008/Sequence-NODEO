import argparse
import os
import time

import torch

from SequentialRegistration import (
    evaluate_sequence_labels,
    filter_patient_paths,
    iter_patient_paths,
    label_sequence_for_registration,
    load_preprocessed_sequence,
    resolve_2d_slice,
    save_per_frame_metrics,
    save_sequence_result,
    select_sequence_window,
    sequence_registration,
)


def main(config):
    device = torch.device(config.device)
    patient_paths = filter_patient_paths(iter_patient_paths(config.sequence_patterns), patient_ids=config.patient_ids)
    if config.max_patients is not None:
        patient_paths = patient_paths[:config.max_patients]
    if len(patient_paths) == 0:
        raise FileNotFoundError("No preprocessed sequence files matched: %s" % config.sequence_patterns)

    config.sequence_to_target = False
    config.wrap_to_target = False
    config.max_target_frames = None
    config.target_after_source = True
    config.adaptive_time = False
    config.frame_intervals = None
    for patient_path in patient_paths:
        sequence, metadata = load_preprocessed_sequence(patient_path)
        patient_id = metadata["patient_id"]
        sequence, source_idx, selected_indices = select_sequence_window(sequence, metadata, config)
        if selected_indices.size != 2:
            raise ValueError("PairwiseRegistration expects exactly one source and one target, got %s" % (
                selected_indices.tolist(),))
        sequence, resolved_slice_index = resolve_2d_slice(sequence, metadata, config)

        print("---Pairwise NODEO for %s---" % patient_id)
        print("Source frame index:", source_idx, "target frame index:", int(selected_indices[1]))
        if resolved_slice_index is not None:
            print("2D registration slice index:", resolved_slice_index)
        t0 = time.time()
        result = sequence_registration(config, device, sequence)
        runtime = time.time() - t0

        patient_savepath = os.path.join(config.savepath, patient_id)
        save_sequence_result(patient_savepath, result)
        import numpy as np
        np.savetxt(os.path.join(patient_savepath, "selected_frame_indices.txt"), selected_indices, fmt="%d")
        if config.per_frame_eval:
            save_per_frame_metrics(config, device, sequence, result, selected_indices, patient_savepath)
        if "labels" in metadata:
            eval_labels_data, eval_voxel_spacing = label_sequence_for_registration(metadata, config, resolved_slice_index)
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
        print("Best loss: %.6f" % result["loss"])
        print("Pairwise Registration Running Time:", runtime)
        print("---Results Saved: %s---" % patient_savepath)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--savepath", type=str, default="./result_pairwise")
    parser.add_argument("--sequence_patterns", type=str, nargs="+", default=["./preprocessed_sequences/*_sequence.npz"])
    parser.add_argument("--patient_ids", type=str, nargs="+", default=None)
    parser.add_argument("--max_patients", type=int, default=None)
    parser.add_argument("--source_frame", type=str, default="es", choices=["first", "ed", "es"])
    parser.add_argument("--source_frame_index", type=int, default=None)
    parser.add_argument("--target_frame", type=str, default="ed", choices=["none", "ed", "es"])
    parser.add_argument("--target_frame_index", type=int, default=None)
    parser.add_argument("--info_path", type=str, default=None)
    parser.add_argument("--info_dir", type=str, default=None)

    parser.add_argument("--network", type=str, default="monai_unet",
                        choices=["conv", "brainnet", "mlp", "monai_unet", "nestedmorph"])
    parser.add_argument("--registration_dim", type=int, default=3, choices=[2, 3])
    parser.add_argument("--slice_index", type=int, default=None)
    parser.add_argument("--slice_label", type=int, default=3)
    parser.add_argument("--ds", type=int, default=2)
    parser.add_argument("--bs", type=int, default=16)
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
    parser.add_argument("--time_encoding", type=str, default="raw", choices=["raw", "fourier"])
    parser.add_argument("--time_condition_scale", type=float, default=0.0)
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
    parser.add_argument("--lambda_Jvol", type=float, default=0.0)
    parser.add_argument("--lambda_df", type=float, default=0.1)
    parser.add_argument("--lambda_v", type=float, default=0.00005)
    parser.add_argument("--lambda_mse", type=float, default=0.0)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--print_every", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--eval_labels", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--per_frame_eval", action="store_true")
    main(parser.parse_args())
