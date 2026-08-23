"""Run ED-to-ES short-axis myocardial mechanics for a patient cohort.

Only short-axis measurements are retained: radial strain (Err/GRS),
circumferential strain (Ecc/GCS), 18-sector peaks and time-to-peak,
circumferential mechanical dispersion, short-axis label geometry, LV/MYO/RV
volumes, LVEF, and deformation quality-control measurements.  Longitudinal
strain and GLS are never calculated.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import traceback


SUMMARY_COLUMNS = [
    "patient_id",
    "status",
    "analyzed_frames",
    "ed_frame",
    "es_frame",
    "spacing_x_mm",
    "spacing_y_mm",
    "spacing_z_mm",
    "peak_GRS_percent",
    "peak_GRS_frame",
    "peak_GCS_percent",
    "peak_GCS_frame",
    "LV_EDV_ml",
    "LV_ESV_ml",
    "LVEF_percent",
    "mechanical_dispersion_Ecc_frames",
    "mechanical_dispersion_Ecc_systolic_percent",
    "peak_geometry_GCS_percent",
    "peak_geometry_GRS_percent",
    "ES_valid_myo_fraction",
    "ES_negative_jacobian_fraction",
    "output_dir",
    "error",
]


def _natural_patient_key(path: Path) -> tuple[str, int]:
    match = re.search(r"(\d+)$", path.name)
    return path.name if match is None else path.name[: match.start()], (
        -1 if match is None else int(match.group(1))
    )


def _flatten_summary(summary: dict, output_dir: Path) -> dict:
    spacing = summary.get("voxel_spacing_mm", [None, None, None])
    row = {column: "" for column in SUMMARY_COLUMNS}
    row.update(
        {
            key: summary[key]
            for key in SUMMARY_COLUMNS
            if key in summary and key not in {"status", "output_dir", "error"}
        }
    )
    row.update(
        {
            "patient_id": summary["patient_id"],
            "status": "ok",
            "spacing_x_mm": spacing[0],
            "spacing_y_mm": spacing[1],
            "spacing_z_mm": spacing[2],
            "output_dir": str(output_dir.resolve()),
            "error": "",
        }
    )
    return row


def _run_one(
    patient_dir_text: str,
    output_subdir: str,
    smoothing_sigma: tuple[float, float, float],
) -> dict:
    # Import inside each worker so multiprocessing starts with a small parent.
    from AnalyzeMyocardialStrainPaperStyle import run

    patient_dir = Path(patient_dir_text)
    output_dir = patient_dir / output_subdir
    try:
        summary = run(patient_dir, output_dir, smoothing_sigma)
        return _flatten_summary(summary, output_dir)
    except Exception as exc:  # Keep the remaining cohort running.
        row = {column: "" for column in SUMMARY_COLUMNS}
        row.update(
            {
                "patient_id": patient_dir.name,
                "status": "failed",
                "output_dir": str(output_dir.resolve()),
                "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
            }
        )
        return row


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/Users/xuanloc/Documents/NODE/NODEO-DIR/nodeo-test-set"),
        help="Directory containing patient* folders.",
    )
    parser.add_argument("--pattern", default="patient*", help="Patient glob pattern.")
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maximum number of naturally sorted patients; use 0 for all.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(2, os.cpu_count() or 1),
        help="Parallel worker processes. Use 1 for minimum memory use.",
    )
    parser.add_argument(
        "--output-subdir",
        default="mechanics/paper_style_strain",
        help="Output directory relative to each patient folder.",
    )
    parser.add_argument(
        "--cohort-output",
        type=Path,
        default=None,
        help="Cohort summary directory (default: DATASET_ROOT/short_axis_batch_results).",
    )
    parser.add_argument(
        "--smoothing-sigma",
        type=float,
        nargs=3,
        default=(1.0, 1.0, 0.35),
        metavar=("X", "Y", "Z"),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset_root = args.dataset_root.resolve()
    patients = sorted(
        (path for path in dataset_root.glob(args.pattern) if path.is_dir()),
        key=_natural_patient_key,
    )
    if args.limit > 0:
        patients = patients[: args.limit]
    if not patients:
        raise SystemExit(f"No patient directories found in {dataset_root}")
    if args.jobs < 1:
        raise SystemExit("--jobs must be at least 1")

    cohort_output = (
        args.cohort_output.resolve()
        if args.cohort_output
        else dataset_root / "short_axis_batch_results"
    )
    cohort_output.mkdir(parents=True, exist_ok=True)
    sigma = tuple(float(value) for value in args.smoothing_sigma)
    print(
        f"Running {len(patients)} patients with {args.jobs} worker(s); "
        "interval=ED-to-ES; components=Err/Ecc only",
        flush=True,
    )

    rows: list[dict] = []
    if args.jobs == 1:
        for index, patient in enumerate(patients, start=1):
            row = _run_one(str(patient), args.output_subdir, sigma)
            rows.append(row)
            print(
                f"[{index:02d}/{len(patients):02d}] {patient.name}: {row['status']}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            futures = {
                executor.submit(
                    _run_one, str(patient), args.output_subdir, sigma
                ): patient
                for patient in patients
            }
            for index, future in enumerate(as_completed(futures), start=1):
                patient = futures[future]
                row = future.result()
                rows.append(row)
                print(
                    f"[{index:02d}/{len(patients):02d}] {patient.name}: {row['status']}",
                    flush=True,
                )

    rows.sort(key=lambda row: _natural_patient_key(Path(str(row["patient_id"]))))
    _write_csv(cohort_output / "short_axis_cohort_summary.csv", rows)
    failed_rows = [row for row in rows if row["status"] != "ok"]
    _write_csv(cohort_output / "failed_patients.csv", failed_rows)
    metadata = {
        "dataset_root": str(dataset_root),
        "number_selected": len(patients),
        "number_succeeded": len(rows) - len(failed_rows),
        "number_failed": len(failed_rows),
        "patient_ids": [patient.name for patient in patients],
        "interval": "ED-to-ES inclusive; normalized 0-100% systolic time",
        "strain_components": ["E_rr", "E_cc"],
        "excluded_components": ["E_ll", "GLS", "all long-axis metrics"],
        "smoothing_sigma_voxels": list(sigma),
    }
    (cohort_output / "batch_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(
        f"Finished: {metadata['number_succeeded']} succeeded, "
        f"{metadata['number_failed']} failed. Summary: "
        f"{cohort_output / 'short_axis_cohort_summary.csv'}",
        flush=True,
    )
    if failed_rows:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
