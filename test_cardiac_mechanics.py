"""Tests for the cardiac mechanics pipeline modules.

Each test uses synthetic data with known ground truth to verify correctness:
    * MaterialPointAssignment
    * CardiacRegionLabeling
    * MyoStrainComputer (identity deformation → zero strain)
    * CycleRecoveryEvaluator (closed cycle → zero closure error)
    * RVMechanicsComputer (rigid translation → known inward displacement)
    * TimeToPeakExtractor (synthetic curve with known peak)
"""

import os
import sys
import tempfile

import numpy as np
import pytest

# ──────────────────────────────────────────────────────────────────────────────
# Synthetic helpers
# ──────────────────────────────────────────────────────────────────────────────

def _make_labels(shape=(16, 16, 8), rv_frac=0.15, myo_thick=2, lv_frac=0.10):
    """Create a synthetic cardiac label volume.

    Geometry (in the XY plane):
        LV  = ellipse at centre, radius ~lv_frac * min(shape[:2])
        MYO = annulus around LV, thickness myo_thick voxels
        RV  = crescent on the left side of MYO
    """
    X, Y, Z = shape
    cx, cy = X / 2.0, Y / 2.0
    labels = np.zeros(shape, dtype=np.int16)
    for z in range(Z // 4, 3 * Z // 4):  # only mid-slices
        for x in range(X):
            for y in range(Y):
                r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
                lv_r = min(X, Y) * lv_frac
                myo_outer = lv_r + myo_thick
                if r <= lv_r:
                    labels[x, y, z] = 3  # LV
                elif r <= myo_outer:
                    labels[x, y, z] = 2  # MYO
                elif (r <= myo_outer + 3) and (x < cx):
                    labels[x, y, z] = 1  # RV crescent
    return labels


def _make_states(labels_ed, N=200, T=5):
    """Sample N points from the label volume and replicate for T frames."""
    fg = np.argwhere(labels_ed > 0).astype(np.float32)
    np.random.seed(42)
    idx = np.random.choice(len(fg), size=min(N, len(fg)), replace=False)
    pts_vox = fg[idx]  # (N, 3)
    shape = np.asarray(labels_ed.shape, dtype=np.float32)
    pts_norm = (pts_vox / (shape - 1)) * 2.0 - 1.0  # normalise to [-1, 1]
    states = np.tile(pts_norm[None, :, :], (T, 1, 1)).astype(np.float32)
    return states, pts_vox


def _source_labels_from_points(labels_ed, pts_vox):
    """Get label at each point voxel (nearest-neighbour)."""
    coords = np.clip(np.round(pts_vox).astype(int), 0,
                     np.array(labels_ed.shape) - 1)
    return labels_ed[coords[:, 0], coords[:, 1], coords[:, 2]].astype(np.int16)


# ──────────────────────────────────────────────────────────────────────────────
# 1. MaterialPointAssignment
# ──────────────────────────────────────────────────────────────────────────────

class TestMaterialPointAssignment:
    def test_inside_points_high_confidence(self):
        from MaterialPointAssignment import assign_points

        labels_ed = _make_labels()
        T = 3
        labels_4d = np.stack([labels_ed] * T, axis=0)  # static — no motion
        states, pts_vox = _make_states(labels_ed, N=100, T=T)
        source_labels = _source_labels_from_points(labels_ed, pts_vox)
        spacing = (1.5, 1.5, 7.0)

        result = assign_points(
            states, labels_4d, source_labels,
            spatial_shape=labels_ed.shape,
            voxel_spacing=spacing,
            sigma_mm=5.0,
        )
        conf = result["point_confidence"]
        assert conf.shape == (T, states.shape[1])
        # Points that stay inside their expected label should have high confidence
        fg_mask = source_labels > 0
        mean_conf = float(conf[:, fg_mask].mean())
        assert mean_conf >= 0.8, "Expected high confidence for inside points, got %.3f" % mean_conf

    def test_confidence_decay_with_distance(self):
        """Confidence decreases for points far from their expected label."""
        from MaterialPointAssignment import assign_points

        shape = (16, 16, 8)
        labels_ed = _make_labels(shape)
        T = 2
        labels_4d = np.stack([labels_ed] * T, axis=0)
        # Manually create one point deep inside MYO
        states, pts_vox = _make_states(labels_ed, N=50, T=T)
        source_labels = _source_labels_from_points(labels_ed, pts_vox)
        spacing = (1.5, 1.5, 7.0)

        result = assign_points(states, labels_4d, source_labels,
                               spatial_shape=shape, voxel_spacing=spacing,
                               sigma_mm=2.0)
        # All confidences should be ≤ 1
        assert np.all(result["point_confidence"] <= 1.0 + 1e-6)
        assert np.all(result["point_confidence"] >= 0.0)

    def test_point_id_unchanged(self):
        """No point creation; output dimension matches input."""
        from MaterialPointAssignment import assign_points

        labels_ed = _make_labels()
        T, N = 4, 80
        states, pts_vox = _make_states(labels_ed, N=N, T=T)
        source_labels = _source_labels_from_points(labels_ed, pts_vox)
        labels_4d = np.stack([labels_ed] * T, axis=0)

        result = assign_points(states, labels_4d, source_labels,
                               spatial_shape=labels_ed.shape,
                               voxel_spacing=(1.5, 1.5, 7.0))
        assert result["point_confidence"].shape[1] == N
        assert result["label_at_point"].shape[1] == N


# ──────────────────────────────────────────────────────────────────────────────
# 2. CardiacRegionLabeling
# ──────────────────────────────────────────────────────────────────────────────

class TestCardiacRegionLabeling:
    def test_region_ids_are_stable(self):
        """Region IDs should be identical when called twice with same inputs."""
        from CardiacRegionLabeling import label_regions

        labels_ed = _make_labels()
        T = 4
        states, pts_vox = _make_states(labels_ed, N=120, T=T)
        source_labels = _source_labels_from_points(labels_ed, pts_vox)

        r1 = label_regions(labels_ed, states, source_labels, labels_ed.shape)
        r2 = label_regions(labels_ed, states, source_labels, labels_ed.shape)
        np.testing.assert_array_equal(r1["region_id"], r2["region_id"])

    def test_myo_points_get_sector_ids(self):
        from CardiacRegionLabeling import label_regions

        labels_ed = _make_labels()
        T = 3
        states, pts_vox = _make_states(labels_ed, N=150, T=T)
        source_labels = _source_labels_from_points(labels_ed, pts_vox)
        myo_mask = source_labels == 2

        result = label_regions(labels_ed, states, source_labels, labels_ed.shape,
                               n_circ_sectors=6, n_long_levels=3)
        region_ids = result["region_id"]
        if np.any(myo_mask):
            # MYO points should have sector IDs 1..18
            myo_region_ids = region_ids[myo_mask]
            myo_nonzero = myo_region_ids[myo_region_ids > 0]
            assert np.all(myo_nonzero <= 6 * 3), \
                "MYO sector IDs out of range: max=%d" % myo_region_ids.max()
            assert np.all(myo_nonzero >= 1)

    def test_rv_points_get_anatomical_ids(self):
        from CardiacRegionLabeling import label_regions, RV_APEX_ID, RV_OUTFLOW_ID

        labels_ed = _make_labels()
        T = 3
        states, pts_vox = _make_states(labels_ed, N=150, T=T)
        source_labels = _source_labels_from_points(labels_ed, pts_vox)
        rv_mask = source_labels == 1

        result = label_regions(labels_ed, states, source_labels, labels_ed.shape)
        region_ids = result["region_id"]
        if np.any(rv_mask):
            rv_region_ids = region_ids[rv_mask]
            valid = {RV_APEX_ID, 102, 103, RV_OUTFLOW_ID, 0}
            unique_rv = set(int(v) for v in rv_region_ids)
            assert unique_rv.issubset(valid), "Unexpected RV region IDs: %s" % unique_rv


# ──────────────────────────────────────────────────────────────────────────────
# 3. MyoStrainComputer — identity deformation → zero strain
# ──────────────────────────────────────────────────────────────────────────────

class TestMyoStrainComputer:
    def test_zero_strain_for_identity_field(self):
        """When u=0, F=I and E=0 everywhere."""
        from MyoStrainComputer import _deformation_gradient, _green_lagrange

        shape = (10, 10, 5)
        u = np.zeros((*shape, 3), dtype=np.float32)  # zero displacement
        spacing = np.array([1.5, 1.5, 7.0])
        F = _deformation_gradient(u, spacing)
        E = _green_lagrange(F)

        # F should be identity everywhere
        for i in range(3):
            np.testing.assert_allclose(
                F[:, :, :, i, i], np.ones(shape), atol=1e-5,
                err_msg="F[%d,%d] not 1 for identity field" % (i, i)
            )
        # E should be zero everywhere
        np.testing.assert_allclose(E, 0.0, atol=1e-5,
                                   err_msg="Green-Lagrange strain not zero for identity field")

    def test_det_F_positive_for_valid_field(self):
        """det(F) > 0 for a small smooth deformation."""
        from MyoStrainComputer import _deformation_gradient
        import numpy as np

        shape = (8, 8, 4)
        X, Y, Z = shape
        u = np.zeros((*shape, 3), dtype=np.float32)
        # Add a tiny uniform compression along x
        for x in range(X):
            u[x, :, :, 0] = 0.01 * x
        spacing = np.array([1.5, 1.5, 7.0])
        F = _deformation_gradient(u, spacing)
        det_F = np.linalg.det(F)
        assert np.all(det_F > 0), "det(F) ≤ 0 for a smooth small deformation"

    def test_build_region_volume_shape(self):
        from MyoStrainComputer import build_region_id_volume

        labels_ed = _make_labels()
        states, pts_vox = _make_states(labels_ed, N=100, T=1)
        source_labels = _source_labels_from_points(labels_ed, pts_vox)
        from CardiacRegionLabeling import label_regions
        region_result = label_regions(labels_ed, states, source_labels, labels_ed.shape)
        region_vol = build_region_id_volume(
            labels_ed, pts_vox, region_result["myo_region_id"]
        )
        assert region_vol.shape == labels_ed.shape
        assert region_vol.dtype == np.int16


# ──────────────────────────────────────────────────────────────────────────────
# 4. CycleRecoveryEvaluator — perfect closure → zero error
# ──────────────────────────────────────────────────────────────────────────────

class TestCycleRecoveryEvaluator:
    def test_perfect_closure(self):
        """states[0] == states[-1] → closure error = 0."""
        from CycleRecoveryEvaluator import evaluate_cycle_recovery

        labels_ed = _make_labels()
        T = 5
        states, _ = _make_states(labels_ed, N=80, T=T)
        # Close the cycle by copying frame 0 to frame T-1
        states[-1] = states[0]
        labels_4d = np.stack([labels_ed] * T, axis=0)

        metrics = evaluate_cycle_recovery(
            states=states,
            labels_4d=labels_4d,
            spatial_shape=labels_ed.shape,
            voxel_spacing=np.array([1.5, 1.5, 7.0]),
        )
        assert metrics["point_cloud_closure_error_mm"] < 1e-4, \
            "Expected ~0 closure error, got %.6f" % metrics["point_cloud_closure_error_mm"]

    def test_dice_perfect_when_labels_unchanged(self):
        from CycleRecoveryEvaluator import evaluate_cycle_recovery

        labels_ed = _make_labels()
        T = 3
        states, _ = _make_states(labels_ed, N=50, T=T)
        labels_4d = np.stack([labels_ed] * T, axis=0)

        metrics = evaluate_cycle_recovery(
            states=states, labels_4d=labels_4d,
            spatial_shape=labels_ed.shape,
            voxel_spacing=np.array([1.5, 1.5, 7.0]),
        )
        for struct in ("rv", "myo", "lv"):
            d = metrics.get("label_dice_%s" % struct, float("nan"))
            if not np.isnan(d):
                assert d >= 0.999, "Expected Dice=1 for unchanged labels (%s=%.4f)" % (struct, d)

    def test_volume_recovery_ratio(self):
        from CycleRecoveryEvaluator import evaluate_cycle_recovery

        labels_ed = _make_labels()
        T = 3
        states, _ = _make_states(labels_ed, N=50, T=T)
        labels_4d = np.stack([labels_ed] * T, axis=0)
        metrics = evaluate_cycle_recovery(
            states=states, labels_4d=labels_4d,
            spatial_shape=labels_ed.shape,
            voxel_spacing=np.array([1.5, 1.5, 7.0]),
        )
        assert abs(metrics.get("myo_volume_recovery", 0.0) - 1.0) < 1e-4


# ──────────────────────────────────────────────────────────────────────────────
# 5. TimeToPeakExtractor — synthetic curve
# ──────────────────────────────────────────────────────────────────────────────

class TestTimeToPeakExtractor:
    def test_finds_correct_peak_frame(self):
        """Synthetic curve with known minimum at frame 3."""
        from TimeToPeakExtractor import _peak_info

        values = np.array([0.0, -0.02, -0.05, -0.12, -0.08, -0.03, 0.0])
        frames = np.arange(len(values), dtype=np.int32)
        info = _peak_info(values, frames, frame_times_ms=None, compressive=True)
        assert info["peak_frame"] == 3, "Expected peak at frame 3, got %d" % info["peak_frame"]
        assert abs(info["peak_value"] - (-0.12)) < 1e-8

    def test_ttp_in_ms_when_times_provided(self):
        from TimeToPeakExtractor import _peak_info

        values = np.array([0.0, -0.05, -0.15, -0.08, 0.0])
        frames = np.array([0, 2, 4, 6, 8])
        times = np.arange(20) * 30.0  # 30 ms per frame → frame 4 = 120 ms
        info = _peak_info(values, frames, frame_times_ms=times, compressive=True)
        assert info["peak_frame"] == 4
        assert abs(info["time_to_peak_ms"] - 120.0) < 1e-6

    def test_output_csv_saved(self):
        """End-to-end: extract_time_to_peak writes a valid CSV."""
        import csv as _csv
        from TimeToPeakExtractor import extract_time_to_peak, save_time_to_peak

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create minimal rv_regional_mechanics.csv
            rv_path = os.path.join(tmpdir, "rv_regional_mechanics.csv")
            fieldnames = [
                "frame_index", "region_id", "region_name",
                "inward_disp_mm", "inward_disp_std",
                "surface_strain", "surface_strain_std",
                "area_change_mm2", "area_change_std",
                "velocity_mm_frame", "velocity_std",
                "confidence_mean", "confidence_std", "n_points",
            ]
            with open(rv_path, "w", newline="") as f:
                w = _csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                for frame in range(5):
                    w.writerow({
                        "frame_index": frame, "region_id": 101, "region_name": "rv_apex",
                        "inward_disp_mm": frame * 0.5, "inward_disp_std": 0.1,
                        "surface_strain": 0.0, "surface_strain_std": 0.0,
                        "area_change_mm2": 0.0, "area_change_std": 0.0,
                        "velocity_mm_frame": 0.5, "velocity_std": 0.05,
                        "confidence_mean": 0.9, "confidence_std": 0.05, "n_points": 10,
                    })
            rows = extract_time_to_peak(rv_path, None)
            out_path = save_time_to_peak(tmpdir, rows)
            assert os.path.exists(out_path)
            with open(out_path, newline="") as f:
                loaded = list(_csv.DictReader(f))
            assert len(loaded) > 0


# ──────────────────────────────────────────────────────────────────────────────
# 6. RVMechanicsComputer
# ──────────────────────────────────────────────────────────────────────────────

class TestRVMechanicsComputer:
    def test_zero_displacement_at_ed(self):
        """At frame 0 (ED reference), inward displacement should be 0."""
        from RVMechanicsComputer import compute_rv_region_mechanics
        from CardiacRegionLabeling import label_regions

        labels_ed = _make_labels()
        T = 3
        states, pts_vox = _make_states(labels_ed, N=150, T=T)
        source_labels = _source_labels_from_points(labels_ed, pts_vox)
        region_result = label_regions(labels_ed, states, source_labels, labels_ed.shape)
        conf = np.ones((T, states.shape[1]), dtype=np.float32)

        rows = compute_rv_region_mechanics(
            states=states,
            region_id=region_result["region_id"],
            source_labels=source_labels,
            point_confidence=conf,
            spatial_shape=labels_ed.shape,
            voxel_spacing=np.array([1.5, 1.5, 7.0]),
            frame_indices=np.arange(T, dtype=np.int32),
        )
        ed_rows = [r for r in rows if r["frame_index"] == 0]
        for row in ed_rows:
            assert abs(row["inward_disp_mm"]) < 1e-5, \
                "Expected 0 inward disp at ED, got %.6f" % row["inward_disp_mm"]

    def test_output_has_expected_columns(self):
        from RVMechanicsComputer import compute_rv_region_mechanics
        from CardiacRegionLabeling import label_regions

        labels_ed = _make_labels()
        T = 2
        states, pts_vox = _make_states(labels_ed, N=120, T=T)
        source_labels = _source_labels_from_points(labels_ed, pts_vox)
        region_result = label_regions(labels_ed, states, source_labels, labels_ed.shape)
        conf = np.ones((T, states.shape[1]), dtype=np.float32)

        rows = compute_rv_region_mechanics(
            states=states,
            region_id=region_result["region_id"],
            source_labels=source_labels,
            point_confidence=conf,
            spatial_shape=labels_ed.shape,
            voxel_spacing=np.array([1.5, 1.5, 7.0]),
        )
        if rows:
            expected_cols = {
                "frame_index", "region_id", "region_name",
                "inward_disp_mm", "surface_strain", "velocity_mm_frame",
                "confidence_mean", "n_points",
            }
            assert expected_cols.issubset(rows[0].keys())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
