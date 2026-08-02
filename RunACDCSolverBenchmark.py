import argparse
import os
import subprocess
import sys
import time


def add_if_not_none(cmd, flag, value):
    if value is not None:
        if isinstance(value, (list, tuple)):
            if len(value) > 0:
                cmd.append(flag)
                cmd.extend([str(v) for v in value])
        else:
            cmd.extend([flag, str(value)])


def build_registration_command(config, solver, device, savepath):
    cmd = [
        sys.executable,
        "SequentialRegistration.py",
        "--sequence_patterns",
    ]
    cmd.extend(config.sequence_patterns)
    cmd.extend([
        "--savepath", savepath,
        "--network", config.network,
        "--ode_solver", solver,
        "--device", device,
        "--base_channels", str(config.base_channels),
        "--monai_num_res_units", str(config.monai_num_res_units),
        "--nestedmorph_heads", str(config.nestedmorph_heads),
        "--nestedmorph_blocks", str(config.nestedmorph_blocks),
        "--steps_per_interval", str(config.steps_per_interval),
        "--velocity_scale", str(config.velocity_scale),
        "--mlp_hidden_channels", str(config.mlp_hidden_channels),
        "--mlp_hidden_layers", str(config.mlp_hidden_layers),
        "--mlp_chunk_size", str(config.mlp_chunk_size),
        "--registration_dim", str(config.registration_dim),
        "--slice_label", str(config.slice_label),
        "--time_channels", str(config.time_channels),
        "--time_encoding", config.time_encoding,
        "--time_condition_scale", str(config.time_condition_scale),
        "--lambda_J", str(config.lambda_J),
        "--lambda_Jvol", str(config.lambda_Jvol),
        "--lambda_df", str(config.lambda_df),
        "--lambda_v", str(config.lambda_v),
        "--lambda_mse", str(config.lambda_mse),
        "--epoches", str(config.epoches),
        "--lr", str(config.lr),
        "--NCC_win", str(config.NCC_win),
        "--grad_clip", str(config.grad_clip),
        "--print_every", str(config.print_every),
        "--source_frame", config.source_frame,
        "--per_frame_eval",
    ])
    cmd.append("--monai_channels")
    cmd.extend([str(channel) for channel in config.monai_channels])
    cmd.append("--monai_strides")
    cmd.extend([str(stride) for stride in config.monai_strides])
    cmd.append("--nestedmorph_channels")
    cmd.extend([str(channel) for channel in config.nestedmorph_channels])

    add_if_not_none(cmd, "--patient_ids", config.patient_ids)
    add_if_not_none(cmd, "--max_patients", config.max_patients)
    add_if_not_none(cmd, "--source_frame_index", config.source_frame_index)
    add_if_not_none(cmd, "--slice_index", config.slice_index)
    add_if_not_none(cmd, "--info_path", config.info_path)
    add_if_not_none(cmd, "--info_dir", config.info_dir)
    add_if_not_none(cmd, "--max_target_frames", config.max_target_frames)
    add_if_not_none(cmd, "--eval_labels", config.eval_labels)

    if config.no_adjoint:
        cmd.append("--no_adjoint")
    if config.save_motion_gif:
        cmd.append("--save_motion_gif")
    if config.gif_overlay_labels:
        cmd.append("--gif_overlay_labels")
    if config.gif_label_contours:
        cmd.append("--gif_label_contours")
    if config.gif_show_label_masks:
        cmd.append("--gif_show_label_masks")
    if config.gif_smooth_predicted_labels:
        cmd.append("--gif_smooth_predicted_labels")
    if config.gif_include_source_frame:
        cmd.append("--gif_include_source_frame")
    add_if_not_none(cmd, "--gif_predicted_label_smoothing_sigma", config.gif_predicted_label_smoothing_sigma)
    add_if_not_none(cmd, "--motion_gif_slice", config.motion_gif_slice)

    return cmd


def stream_process(name, process, log_file):
    with open(log_file, "a") as log:
        log.write("\n--- %s started ---\n" % name)
        log.flush()
        for line in process.stdout:
            sys.stdout.write("[%s] %s" % (name, line))
            log.write(line)
            log.flush()


def main(config):
    os.makedirs(config.save_root, exist_ok=True)
    rk_savepath = os.path.join(config.save_root, "RK")
    euler_savepath = os.path.join(config.save_root, "Euler")
    os.makedirs(rk_savepath, exist_ok=True)
    os.makedirs(euler_savepath, exist_ok=True)

    jobs = [
        ("RK", build_registration_command(config, "RK", config.rk_device, rk_savepath), os.path.join(config.save_root, "RK.log")),
        ("Euler", build_registration_command(config, "Euler", config.euler_device, euler_savepath), os.path.join(config.save_root, "Euler.log")),
    ]

    print("Launching solver benchmark:")
    for name, cmd, log_file in jobs:
        print("%s -> %s" % (name, " ".join(cmd)))
        with open(log_file, "w") as log:
            log.write(" ".join(cmd) + "\n")

    processes = []
    for name, cmd, log_file in jobs:
        process = subprocess.Popen(
            cmd,
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        processes.append((name, process, log_file))

    import threading

    threads = []
    for name, process, log_file in processes:
        thread = threading.Thread(target=stream_process, args=(name, process, log_file), daemon=True)
        thread.start()
        threads.append(thread)

    failed = []
    t0 = time.time()
    for name, process, _ in processes:
        return_code = process.wait()
        if return_code != 0:
            failed.append((name, return_code))
    for thread in threads:
        thread.join(timeout=2)

    print("Parallel benchmark running time: %.2f seconds" % (time.time() - t0))
    if failed:
        raise RuntimeError("Solver jobs failed: %s" % failed)

    summary_cmd = [
        sys.executable,
        "SummarizeSolverBenchmark.py",
        "--benchmark_root", config.save_root,
        "--output_csv", os.path.join(config.save_root, "solver_comparison_summary.csv"),
    ]
    subprocess.check_call(summary_cmd, cwd=os.path.dirname(os.path.abspath(__file__)))
    print("Summary saved:", os.path.join(config.save_root, "solver_comparison_summary.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_patterns", type=str, nargs="+", default=["./preprocessed_acdc_test/*_sequence.npz"],
                        help="Preprocessed ACDC test sequence npz files.")
    parser.add_argument("--save_root", type=str, default="./result_acdc_test_solver_benchmark")
    parser.add_argument("--rk_device", type=str, default="cuda:0")
    parser.add_argument("--euler_device", type=str, default="cuda:1")
    parser.add_argument("--patient_ids", type=str, nargs="+", default=None)
    parser.add_argument("--max_patients", type=int, default=None)
    parser.add_argument("--source_frame", type=str, default="ed", choices=["first", "ed", "es"])
    parser.add_argument("--source_frame_index", type=int, default=None)
    parser.add_argument("--info_path", type=str, default=None)
    parser.add_argument("--info_dir", type=str, default=None)
    parser.add_argument("--max_target_frames", type=int, default=None)

    parser.add_argument("--network", type=str, default="monai_unet",
                        choices=["conv", "brainnet", "mlp", "monai_unet", "nestedmorph"])
    parser.add_argument("--registration_dim", type=int, default=3, choices=[2, 3])
    parser.add_argument("--slice_index", type=int, default=None)
    parser.add_argument("--slice_label", type=int, default=3)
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
    parser.add_argument("--steps_per_interval", type=int, default=8)
    parser.add_argument("--no_adjoint", action="store_true")
    parser.add_argument("--epoches", type=int, default=800)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--NCC_win", type=int, default=21)
    parser.add_argument("--lambda_J", type=float, default=3.5)
    parser.add_argument("--lambda_Jvol", type=float, default=0.0)
    parser.add_argument("--lambda_df", type=float, default=0.1)
    parser.add_argument("--lambda_v", type=float, default=0.00005)
    parser.add_argument("--lambda_mse", type=float, default=0.0)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--print_every", type=int, default=20)
    parser.add_argument("--eval_labels", type=int, nargs="+", default=[1, 2, 3])

    parser.add_argument("--save_motion_gif", action="store_true")
    parser.add_argument("--gif_overlay_labels", action="store_true")
    parser.add_argument("--gif_label_contours", action="store_true")
    parser.add_argument("--gif_show_label_masks", action="store_true")
    parser.add_argument("--gif_smooth_predicted_labels", action="store_true")
    parser.add_argument("--gif_predicted_label_smoothing_sigma", type=float, default=0.8)
    parser.add_argument("--gif_include_source_frame", action="store_true")
    parser.add_argument("--motion_gif_slice", type=int, default=None)
    main(parser.parse_args())
