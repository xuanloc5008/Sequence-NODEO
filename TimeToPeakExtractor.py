"""Extract time-to-peak, peak values, velocities and mechanical dispersion.

For each regional mechanics curve S_R(t), this module finds:
    * Peak strain or displacement (most negative for compressive strain,
      most positive for RV inward displacement).
    * Time-to-peak (TTP) in ms or frame units.
    * Peak velocity dS/dt at the peak frame.
    * Mechanical dispersion: std(TTP) across all regions of the same type.

Input: ``rv_regional_mechanics.csv`` and ``myo_sector_strain.csv``
Output: ``time_to_peak.csv``

Column specification
--------------------
structure       : "rv" or "myo"
region_id       : int
region_name     : str
metric          : "inward_disp_mm" | "E_cc" | "E_rr" | "E_ll"
peak_value      : float
peak_frame      : int
time_to_peak_ms : float (NaN if frame_times_ms not provided)
peak_velocity   : float (|ΔS/Δt| at peak frame)
mechanical_dispersion_frames : float (std of peak_frame across all regions
                                       of this structure, computed post-hoc)
"""

from __future__ import annotations

import csv
import os
from collections import defaultdict

import numpy as np


def _load_rv_mechanics(path: str) -> dict[int, dict[str, np.ndarray]]:
    """Load rv_regional_mechanics.csv → {region_id: {metric: array[T]}}."""
    data: dict[int, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    frames_by_region: dict[int, list] = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rid = int(row["region_id"])
            frames_by_region[rid].append(int(row["frame_index"]))
            data[rid]["inward_disp_mm"].append(float(row["inward_disp_mm"]))
            data[rid]["velocity_mm_frame"].append(float(row["velocity_mm_frame"]))
            data[rid]["surface_strain"].append(float(row["surface_strain"]))

    result: dict[int, dict[str, np.ndarray]] = {}
    for rid, metrics in data.items():
        order = np.argsort(frames_by_region[rid])
        result[rid] = {
            "frames": np.asarray(frames_by_region[rid])[order],
            "inward_disp_mm": np.asarray(metrics["inward_disp_mm"])[order],
            "velocity_mm_frame": np.asarray(metrics["velocity_mm_frame"])[order],
            "surface_strain": np.asarray(metrics["surface_strain"])[order],
        }
    return result


def _load_myo_strain(path: str) -> dict[int, dict[str, np.ndarray]]:
    """Load myo_sector_strain.csv → {sector_id: {metric: array[T]}}."""
    data: dict[int, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    frames_by_sector: dict[int, list] = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            sid = int(row["sector_id"])
            frames_by_sector[sid].append(int(row["frame_index"]))
            data[sid]["E_cc"].append(float(row["E_cc_mean"]))
            data[sid]["E_rr"].append(float(row["E_rr_mean"]))
            data[sid]["E_ll"].append(float(row["E_ll_mean"]))

    result: dict[int, dict[str, np.ndarray]] = {}
    for sid, metrics in data.items():
        order = np.argsort(frames_by_sector[sid])
        result[sid] = {
            "frames": np.asarray(frames_by_sector[sid])[order],
            "E_cc": np.asarray(metrics["E_cc"])[order],
            "E_rr": np.asarray(metrics["E_rr"])[order],
            "E_ll": np.asarray(metrics["E_ll"])[order],
        }
    return result


def _peak_info(
        values: np.ndarray,
        frames: np.ndarray,
        frame_times_ms: np.ndarray | None,
        compressive: bool = True) -> dict:
    """Find peak of a mechanics curve.

    Parameters
    ----------
    values : 1-D array of metric values over time.
    frames : corresponding frame indices.
    frame_times_ms : optional array mapping frame index → time in ms.
    compressive : if True, peak = most negative (strain). If False = most positive.

    Returns
    -------
    dict with peak_value, peak_frame, time_to_peak_ms, peak_velocity.
    """
    if len(values) == 0:
        return {
            "peak_value": np.nan,
            "peak_frame": -1,
            "time_to_peak_ms": np.nan,
            "peak_velocity": np.nan,
        }
    if compressive:
        peak_idx = int(np.argmin(values))
    else:
        peak_idx = int(np.argmax(values))

    peak_value = float(values[peak_idx])
    peak_frame = int(frames[peak_idx])

    # Time-to-peak
    if frame_times_ms is not None and peak_frame < len(frame_times_ms):
        ttp = float(frame_times_ms[peak_frame])
    else:
        ttp = float(np.nan)

    # Peak velocity: |ΔS| at peak frame
    if peak_idx == 0:
        peak_velocity = 0.0
    else:
        dt = float(frames[peak_idx] - frames[peak_idx - 1])
        dt = max(dt, 1.0)
        peak_velocity = float(abs(values[peak_idx] - values[peak_idx - 1]) / dt)

    return {
        "peak_value": peak_value,
        "peak_frame": peak_frame,
        "time_to_peak_ms": ttp,
        "peak_velocity": peak_velocity,
    }


def extract_time_to_peak(
        rv_mechanics_path: str | None,
        myo_strain_path: str | None,
        frame_times_ms: np.ndarray | None = None) -> list[dict]:
    """Build the full time-to-peak table.

    Parameters
    ----------
    rv_mechanics_path : path to rv_regional_mechanics.csv (or None to skip).
    myo_strain_path : path to myo_sector_strain.csv (or None to skip).
    frame_times_ms : optional array[T] giving the time in ms of each original
        cardiac frame index.  If None, time_to_peak_ms will be NaN.

    Returns
    -------
    List of dicts for the output CSV.
    """
    rows: list[dict] = []

    # --- RV ---
    if rv_mechanics_path is not None and os.path.exists(rv_mechanics_path):
        rv_data = _load_rv_mechanics(rv_mechanics_path)
        rv_peak_frames: list[int] = []
        rv_rows_temp: list[dict] = []
        for rid, metrics in rv_data.items():
            info = _peak_info(
                metrics["inward_disp_mm"],
                metrics["frames"],
                frame_times_ms,
                compressive=False,   # RV inward displacement is positive at peak
            )
            rv_peak_frames.append(info["peak_frame"])
            rv_rows_temp.append({
                "structure": "rv",
                "region_id": rid,
                "region_name": "",
                "metric": "inward_disp_mm",
                **info,
            })
        # Mechanical dispersion (std of TTP across regions)
        valid_peak_frames = [f for f in rv_peak_frames if f >= 0]
        rv_dispersion = float(np.std(valid_peak_frames)) if len(valid_peak_frames) > 1 else np.nan
        for row in rv_rows_temp:
            row["mechanical_dispersion_frames"] = rv_dispersion
            rows.append(row)

    # --- MYO circumferential strain ---
    if myo_strain_path is not None and os.path.exists(myo_strain_path):
        myo_data = _load_myo_strain(myo_strain_path)
        for metric_name, compressive in [("E_cc", True), ("E_rr", False), ("E_ll", True)]:
            myo_peak_frames: list[int] = []
            myo_rows_temp: list[dict] = []
            for sid, metrics in myo_data.items():
                info = _peak_info(
                    metrics[metric_name],
                    metrics["frames"],
                    frame_times_ms,
                    compressive=compressive,
                )
                myo_peak_frames.append(info["peak_frame"])
                myo_rows_temp.append({
                    "structure": "myo",
                    "region_id": sid,
                    "region_name": "",
                    "metric": metric_name,
                    **info,
                })
            valid_myo_peak = [f for f in myo_peak_frames if f >= 0]
            dispersion = float(np.std(valid_myo_peak)) if len(valid_myo_peak) > 1 else np.nan
            for row in myo_rows_temp:
                row["mechanical_dispersion_frames"] = dispersion
                rows.append(row)

    return rows


def save_time_to_peak(output_dir: str, rows: list[dict]) -> str:
    """Save ``time_to_peak.csv``."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "time_to_peak.csv")
    fieldnames = [
        "structure", "region_id", "region_name", "metric",
        "peak_value", "peak_frame", "time_to_peak_ms",
        "peak_velocity", "mechanical_dispersion_frames",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path
