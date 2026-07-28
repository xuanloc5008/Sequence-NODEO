import argparse
import csv
import glob
import math
import os

NAN = float("nan")


def read_csv(path):
    if not os.path.exists(path):
        return None, None
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    return reader.fieldnames, rows


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return NAN


def nanmean(values):
    finite = [float(value) for value in values if value is not None and not math.isnan(float(value))]
    if not finite:
        return NAN
    return sum(finite) / len(finite)


def nanstd(values):
    finite = [float(value) for value in values if value is not None and not math.isnan(float(value))]
    if not finite:
        return NAN
    mean = sum(finite) / len(finite)
    return math.sqrt(sum((value - mean) ** 2 for value in finite) / len(finite))


def summarize_per_frame(patient_dir):
    _, rows = read_csv(os.path.join(patient_dir, "per_frame_metrics.csv"))
    if rows is None:
        return {}
    return {
        "n_frames": len(rows),
        "ncc_loss_mean": nanmean([safe_float(row.get("ncc_loss")) for row in rows]),
        "mse_mean": nanmean([safe_float(row.get("mse")) for row in rows]),
        "negative_jacobian_ratio_mean": nanmean([safe_float(row.get("negative_jacobian_ratio")) for row in rows]),
        "jacobian_volume_error_mean": nanmean([safe_float(row.get("mean_abs_abs_jdet_minus_1")) for row in rows]),
        "df_mean": nanmean([safe_float(row.get("df_mean")) for row in rows]),
        "df_max_mean": nanmean([safe_float(row.get("df_max")) for row in rows]),
    }


def summarize_labels(patient_dir):
    _, rows = read_csv(os.path.join(patient_dir, "label_metrics.csv"))
    if rows is None:
        return {}
    return {
        "dice_mean": nanmean([safe_float(row.get("dice")) for row in rows]),
        "mcd_vox_mean": nanmean([safe_float(row.get("mcd_vox")) for row in rows]),
        "mcd_mm_mean": nanmean([safe_float(row.get("mcd_mm")) for row in rows]),
    }


def displacement_spatial_grad_l2(np_module, df):
    terms = []
    if df.shape[0] > 1:
        terms.append(np_module.square(df[1:, :, :, :] - df[:-1, :, :, :]).mean())
    if df.shape[1] > 1:
        terms.append(np_module.square(df[:, 1:, :, :] - df[:, :-1, :, :]).mean())
    if df.shape[2] > 1:
        terms.append(np_module.square(df[:, :, 1:, :] - df[:, :, :-1, :]).mean())
    if not terms:
        return NAN
    return float(np_module.mean(terms))


def summarize_displacement_fields(patient_dir):
    try:
        import numpy as np
        import nibabel as nib
    except ImportError:
        return {
            "df_file_count": len(glob.glob(os.path.join(patient_dir, "df_t*.nii.gz"))),
            "df_spatial_grad_l2_mean": NAN,
            "df_mag_mean_from_files": NAN,
            "df_mag_max_from_files": NAN,
        }

    paths = sorted(glob.glob(os.path.join(patient_dir, "df_t*.nii.gz")))
    grad_values = []
    mag_mean_values = []
    mag_max_values = []
    for path in paths:
        df = nib.load(path).get_fdata().astype(np.float32)
        if df.ndim == 5 and df.shape[-2] == 1 and df.shape[-1] == 3:
            df = df[:, :, :, 0, :]
        if df.ndim != 4 or df.shape[-1] != 3:
            continue
        mag = np.sqrt(np.square(df).sum(axis=-1))
        mag_mean_values.append(float(mag.mean()))
        mag_max_values.append(float(mag.max()))
        grad_values.append(displacement_spatial_grad_l2(np, df))
    return {
        "df_file_count": len(paths),
        "df_spatial_grad_l2_mean": nanmean(grad_values),
        "df_mag_mean_from_files": nanmean(mag_mean_values),
        "df_mag_max_from_files": nanmean(mag_max_values),
    }


def collect_patient_summary(solver, patient_dir):
    row = {
        "solver": solver,
        "patient_id": os.path.basename(patient_dir.rstrip(os.sep)),
    }
    row.update(summarize_per_frame(patient_dir))
    row.update(summarize_labels(patient_dir))
    row.update(summarize_displacement_fields(patient_dir))
    return row


def aggregate_solver_rows(solver, rows):
    numeric_keys = sorted({key for row in rows for key in row.keys() if key not in ("solver", "patient_id")})
    out = {
        "solver": solver,
        "patient_id": "MEAN",
    }
    for key in numeric_keys:
        out[key] = nanmean([row.get(key, NAN) for row in rows])
        out[key + "_std"] = nanstd([row.get(key, NAN) for row in rows])
    return out


def format_value(value):
    if isinstance(value, str):
        return value
    try:
        if math.isnan(float(value)):
            return "nan"
    except (TypeError, ValueError):
        pass
    if isinstance(value, int):
        return str(value)
    return "%.6g" % float(value)


def print_markdown_table(rows, columns):
    print("| " + " | ".join(columns) + " |")
    print("| " + " | ".join(["---"] * len(columns)) + " |")
    for row in rows:
        print("| " + " | ".join(format_value(row.get(col, NAN)) for col in columns) + " |")


def main(config):
    all_rows = []
    aggregate_rows = []
    for solver in config.solvers:
        solver_dir = os.path.join(config.benchmark_root, solver)
        patient_dirs = sorted([path for path in glob.glob(os.path.join(solver_dir, "*")) if os.path.isdir(path)])
        solver_rows = [collect_patient_summary(solver, patient_dir) for patient_dir in patient_dirs]
        all_rows.extend(solver_rows)
        if solver_rows:
            aggregate_rows.append(aggregate_solver_rows(solver, solver_rows))

    if not all_rows:
        raise FileNotFoundError("No patient result folders found under %s" % config.benchmark_root)

    output_columns = sorted({key for row in all_rows + aggregate_rows for key in row.keys()})
    preferred = [
        "solver", "patient_id", "n_frames", "ncc_loss_mean", "mse_mean", "dice_mean", "mcd_mm_mean", "mcd_vox_mean",
        "negative_jacobian_ratio_mean", "jacobian_volume_error_mean",
        "df_spatial_grad_l2_mean", "df_mean", "df_max_mean", "df_file_count",
    ]
    output_columns = [col for col in preferred if col in output_columns] + [
        col for col in output_columns if col not in preferred
    ]

    os.makedirs(os.path.dirname(config.output_csv) or ".", exist_ok=True)
    with open(config.output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=output_columns)
        writer.writeheader()
        for row in all_rows + aggregate_rows:
            writer.writerow(row)

    print("Saved solver comparison CSV:", config.output_csv)
    table_columns = [
        col for col in [
            "solver", "patient_id", "n_frames", "ncc_loss_mean", "mse_mean", "dice_mean", "mcd_mm_mean", "mcd_vox_mean",
            "negative_jacobian_ratio_mean", "jacobian_volume_error_mean", "df_spatial_grad_l2_mean",
        ] if col in output_columns
    ]
    print_markdown_table(aggregate_rows, table_columns)
    print("Note: ACDC has no ground-truth deformation fields; displacement-field accuracy is reported by image/label alignment and deformation regularity proxies.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark_root", type=str, default="./result_acdc_test_solver_benchmark")
    parser.add_argument("--solvers", type=str, nargs="+", default=["RK", "Euler"])
    parser.add_argument("--output_csv", type=str, default="./result_acdc_test_solver_benchmark/solver_comparison_summary.csv")
    main(parser.parse_args())
