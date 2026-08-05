"""Plot cardiac mechanics and strain curves from pipeline CSV outputs.

Generates comprehensive, publication-quality figures for:
    1. RV Regional Kinematics (inward displacement, surface strain, velocity)
    2. MYO Sector Strain Curves (circumferential Ecc, radial Err, longitudinal Ell, principal E1)
    3. Peak Strain & Time-to-Peak Distribution
    4. Combined Summary Panel

Inputs:
    * rv_regional_mechanics.csv
    * myo_sector_strain.csv
    * time_to_peak.csv
    * cycle_recovery_metrics.csv

Outputs:
    Saves PNG figures into <output_dir>/plots/
"""

from __future__ import annotations

import argparse
import csv
import os

import matplotlib.pyplot as plt
import numpy as np


# Set clean matplotlib styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 14,
    "lines.linewidth": 2.0,
})

# Palette definitions
RV_PALETTE = {
    "rv_apex": "#1f77b4",     # Blue
    "rv_mid": "#2ca02c",      # Green
    "rv_inflow": "#ff7f0e",   # Orange
    "rv_outflow": "#d62728",  # Red
}

LEVEL_PALETTE = {
    "apex": "#3498db",   # Bright Blue
    "mid": "#2ecc71",    # Bright Green
    "base": "#e74c3c",   # Coral Red
}


def load_csv_rows(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ──────────────────────────────────────────────────────────────────────────────
# 1. Plot RV Regional Kinematics
# ──────────────────────────────────────────────────────────────────────────────

def plot_rv_kinematics(rv_rows: list[dict], save_path: str) -> str:
    """Plot Inward Displacement, Surface Strain, and Velocity over time for RV regions."""
    if not rv_rows:
        return ""

    # Group by region_name -> frames, inward_disp, surface_strain, velocity
    regions: dict[str, dict[str, list]] = {}
    for r in rv_rows:
        name = r["region_name"]
        if name not in regions:
            regions[name] = {"frame": [], "disp": [], "strain": [], "vel": [], "conf": []}
        regions[name]["frame"].append(int(r["frame_index"]))
        regions[name]["disp"].append(float(r["inward_disp_mm"]))
        regions[name]["strain"].append(float(r["surface_strain"]))
        regions[name]["vel"].append(float(r["velocity_mm_frame"]))
        regions[name]["conf"].append(float(r["confidence_mean"]))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)

    for name, data in sorted(regions.items()):
        color = RV_PALETTE.get(name, "#7f7f7f")
        frames = np.asarray(data["frame"])
        label_title = name.replace("_", " ").title()

        # Subplot 1: Inward Displacement
        axes[0].plot(frames, data["disp"], marker="o", label=label_title, color=color)

        # Subplot 2: Surface Strain
        axes[1].plot(frames, data["strain"], marker="s", label=label_title, color=color)

        # Subplot 3: Velocity
        axes[2].plot(frames, data["vel"], marker="^", label=label_title, color=color)

    axes[0].set_ylabel("Inward Displacement (mm)")
    axes[0].set_title("RV Inward Displacement")
    axes[0].axhline(0, color="gray", linestyle="--", linewidth=0.8)

    axes[1].set_ylabel("Surface Strain (ΔA / A₀)")
    axes[1].set_title("RV Regional Surface Strain")
    axes[1].axhline(0, color="gray", linestyle="--", linewidth=0.8)

    axes[2].set_ylabel("Velocity (mm / frame)")
    axes[2].set_title("RV Regional Velocity")

    for ax in axes:
        ax.set_xlabel("Frame Index")
        ax.legend(loc="best", frameon=True)
        ax.set_xticks(np.arange(min(frames), max(frames) + 1, max(1, len(frames) // 6)))

    fig.suptitle("4D Right Ventricular Regional Kinematics", y=1.02)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return save_path


# ──────────────────────────────────────────────────────────────────────────────
# 2. Plot MYO Strain Curves
# ──────────────────────────────────────────────────────────────────────────────

def plot_myo_strain(myo_rows: list[dict], save_path: str) -> str:
    """Plot E_cc, E_rr, E_ll, and E1 strain curves across frames."""
    if not myo_rows:
        return ""

    # Group sectors by level (apex, mid, base)
    # sector_name is e.g. "myo_apex_s1", "myo_mid_s2", "myo_base_s3"
    level_data: dict[str, dict[int, dict[str, list]]] = {
        "apex": {}, "mid": {}, "base": {}
    }

    all_frames = sorted(list(set(int(r["frame_index"]) for r in myo_rows)))

    for r in myo_rows:
        name = r["sector_name"]
        frame = int(r["frame_index"])
        # Extract level
        level = "mid"
        if "apex" in name:
            level = "apex"
        elif "base" in name:
            level = "base"

        sid = int(r["sector_id"])
        if sid not in level_data[level]:
            level_data[level][sid] = {"frame": [], "Ecc": [], "Err": [], "Ell": [], "E1": []}

        level_data[level][sid]["frame"].append(frame)
        level_data[level][sid]["Ecc"].append(float(r["E_cc_mean"]))
        level_data[level][sid]["Err"].append(float(r["E_rr_mean"]))
        level_data[level][sid]["Ell"].append(float(r["E_ll_mean"]))
        level_data[level][sid]["E1"].append(float(r["E1_mean"]))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)

    metrics = [
        ("Ecc", "Circumferential Strain (E_cc)", axes[0, 0]),
        ("Err", "Radial Strain (E_rr)", axes[0, 1]),
        ("Ell", "Longitudinal Strain (E_ll)", axes[1, 0]),
        ("E1", "Principal Strain (E1)", axes[1, 1]),
    ]

    for metric_key, title, ax in metrics:
        ax.set_title(title)
        ax.set_ylabel("Strain")
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)

        for level_name, color in LEVEL_PALETTE.items():
            sectors = level_data[level_name]
            if not sectors:
                continue

            # Compute mean and std across sectors for this level per frame
            frame_vals: dict[int, list[float]] = {f: [] for f in all_frames}
            for sid, sdata in sectors.items():
                for f, v in zip(sdata["frame"], sdata[metric_key]):
                    frame_vals[f].append(v)

            means = [np.mean(frame_vals[f]) if frame_vals[f] else np.nan for f in all_frames]
            stds = [np.std(frame_vals[f]) if frame_vals[f] else np.nan for f in all_frames]

            means = np.asarray(means)
            stds = np.asarray(stds)
            frames_arr = np.asarray(all_frames)

            ax.plot(frames_arr, means, label=f"MYO {level_name.capitalize()}", color=color, marker="o")
            ax.fill_between(frames_arr, means - stds, means + stds, color=color, alpha=0.18)

        ax.legend(loc="best", frameon=True)

    for ax in [axes[1, 0], axes[1, 1]]:
        ax.set_xlabel("Frame Index")

    fig.suptitle("4D Myocardial Strain Tensor Components (Mean ± SD per Level)", y=1.01)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return save_path


# ──────────────────────────────────────────────────────────────────────────────
# 3. Plot Time-to-Peak & Peak Distribution
# ──────────────────────────────────────────────────────────────────────────────

def plot_time_to_peak(ttp_rows: list[dict], save_path: str) -> str:
    """Bar charts for Peak Strain and Time-to-Peak across sectors/regions."""
    if not ttp_rows:
        return ""

    # Filter MYO Ecc rows and RV inward_disp rows
    myo_ecc = [r for r in ttp_rows if r["structure"] == "myo" and r["metric"] == "E_cc"]
    rv_disp = [r for r in ttp_rows if r["structure"] == "rv" and r["metric"] == "inward_disp_mm"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Subplot 1: MYO Peak Circumferential Strain (E_cc)
    if myo_ecc:
        names = [r["region_name"].replace("myo_", "") for r in myo_ecc]
        peaks = [float(r["peak_value"]) for r in myo_ecc]
        ttp_frames = [int(r["peak_frame"]) for r in myo_ecc]

        colors = []
        for n in names:
            if "apex" in n:
                colors.append(LEVEL_PALETTE["apex"])
            elif "base" in n:
                colors.append(LEVEL_PALETTE["base"])
            else:
                colors.append(LEVEL_PALETTE["mid"])

        bars = axes[0].bar(range(len(names)), peaks, color=colors, alpha=0.85, edgecolor="black", linewidth=0.5)
        axes[0].set_xticks(range(len(names)))
        axes[0].set_xticklabels(names, rotation=60, ha="right")
        axes[0].set_ylabel("Peak E_cc Strain (Compressive < 0)")
        axes[0].set_title("MYO Sector Peak Circumferential Strain")
        axes[0].axhline(0, color="black", linewidth=0.8)

        # Annotate peak frame on top of bars
        for bar, pf in zip(bars, ttp_frames):
            yval = bar.get_height()
            offset = -0.01 if yval < 0 else 0.005
            axes[0].text(bar.get_x() + bar.get_width() / 2.0, yval + offset, f"f{pf}",
                         ha="center", va="bottom" if yval < 0 else "top", fontsize=8, color="darkblue")

    # Subplot 2: RV Peak Inward Displacement
    if rv_disp:
        names = [r["region_name"].replace("rv_", "").capitalize() for r in rv_disp]
        peaks = [float(r["peak_value"]) for r in rv_disp]
        ttp_frames = [int(r["peak_frame"]) for r in rv_disp]
        colors = [RV_PALETTE.get(r["region_name"], "#7f7f7f") for r in rv_disp]

        bars = axes[1].bar(range(len(names)), peaks, color=colors, alpha=0.85, edgecolor="black", linewidth=0.5)
        axes[1].set_xticks(range(len(names)))
        axes[1].set_xticklabels(names)
        axes[1].set_ylabel("Peak Inward Displacement (mm)")
        axes[1].set_title("RV Regional Peak Contraction")
        axes[1].axhline(0, color="black", linewidth=0.8)

        for bar, pf in zip(bars, ttp_frames):
            yval = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2.0, yval + 0.1, f"Frame {pf}",
                         ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.suptitle("Peak Contraction & Regional Time-to-Peak Summary", y=1.02)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return save_path


# ──────────────────────────────────────────────────────────────────────────────
# 4. Master Plot Execution
# ──────────────────────────────────────────────────────────────────────────────

def plot_all_mechanics(mechanics_dir: str, plots_dir: str | None = None) -> dict[str, str]:
    if plots_dir is None:
        plots_dir = os.path.join(mechanics_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    rv_rows = load_csv_rows(os.path.join(mechanics_dir, "rv_regional_mechanics.csv"))
    myo_rows = load_csv_rows(os.path.join(mechanics_dir, "myo_sector_strain.csv"))
    ttp_rows = load_csv_rows(os.path.join(mechanics_dir, "time_to_peak.csv"))

    out_paths = {}

    # Plot 1: RV Kinematics
    rv_path = plot_rv_kinematics(rv_rows, os.path.join(plots_dir, "rv_regional_kinematics.png"))
    if rv_path:
        out_paths["rv_kinematics"] = rv_path

    # Plot 2: MYO Strain
    myo_path = plot_myo_strain(myo_rows, os.path.join(plots_dir, "myo_sector_strain_curves.png"))
    if myo_path:
        out_paths["myo_strain"] = myo_path

    # Plot 3: Time-to-Peak
    ttp_path = plot_time_to_peak(ttp_rows, os.path.join(plots_dir, "time_to_peak_summary.png"))
    if ttp_path:
        out_paths["time_to_peak"] = ttp_path

    return out_paths


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Plot cardiac mechanics and strain curves from CSVs.")
    p.add_argument("--mechanics_dir", type=str, required=True, help="Directory containing mechanics CSVs.")
    p.add_argument("--plots_dir", type=str, default=None, help="Output directory for plots.")
    return p


def main(args: argparse.Namespace) -> None:
    print(f"Plotting cardiac mechanics from: {args.mechanics_dir}")
    saved = plot_all_mechanics(args.mechanics_dir, args.plots_dir)
    for name, path in saved.items():
        print(f"  ✓ [{name}]: {path}")


if __name__ == "__main__":
    main(build_parser().parse_args())
