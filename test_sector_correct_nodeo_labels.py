import unittest
import os
import tempfile

import imageio.v2 as imageio
import numpy as np
from scipy import ndimage

from SectorCorrectNODEOLabels import (
    LV_LABEL,
    MYO_LABEL,
    betti,
    constrained_shortest_path,
    correct_rv,
    correct_label_sequence,
    enforce_single_myo_ring,
    integrate_sector_areas,
    propagate_rv_between_nodeo_fields,
    redraw_slice_with_myo_priority,
    save_sector_correction_gif,
    smooth_myo_contours,
    sliding_window_interpolate,
    topology_metrics,
    topology_ok,
)


def make_ring_slice(shape=(81, 81), center=(40, 40)):
    yy, xx = np.indices(shape)
    dy = yy - center[0]
    dx = xx - center[1]
    radius = np.hypot(dx, dy)
    theta = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)
    outer_radius = np.full(shape, 22.0)
    outer_radius[(theta < np.pi / 5.0)] = 31.0
    labels = np.zeros(shape, dtype=np.int16)
    labels[radius <= outer_radius] = MYO_LABEL
    labels[radius <= 12.0] = LV_LABEL
    return labels


class SectorCorrectionTests(unittest.TestCase):
    def test_window_interpolates_every_sector_and_preserves_area(self):
        values = np.asarray([1.0, 1.0, 10.0, 1.0, 1.0])
        actual = sliding_window_interpolate(values, window_size=3)
        np.testing.assert_allclose(actual, [1.0, 4.0, 4.0, 4.0, 1.0])
        self.assertAlmostEqual(float(actual.sum()), float(values.sum()))

    def test_sector_area_is_physical_indicator_integral(self):
        mask = np.asarray([[1, 0], [1, 1]], dtype=bool)
        sectors = np.asarray([[0, 0], [1, 1]], dtype=np.int32)
        actual = integrate_sector_areas(mask, sectors, n_sectors=2, pixel_area=2.5)
        np.testing.assert_allclose(actual, [2.5, 5.0])

    def test_topology_does_not_gate_slice_correction(self):
        label_slice = make_ring_slice()
        self.assertTrue(topology_ok(topology_metrics(label_slice)))
        labels = label_slice[np.newaxis, :, :, np.newaxis]
        corrected, slice_rows, sector_rows = correct_label_sequence(
            labels,
            n_sectors=36,
            window_size=5,
            pixel_spacing=(1.0, 1.0),
        )
        self.assertEqual(corrected.shape, labels.shape)
        self.assertEqual(slice_rows[0]["topology_error_before"], 0)
        self.assertEqual(slice_rows[0]["sector_interpolated"], 1)
        self.assertGreater(slice_rows[0]["changed_voxels"], 0)
        self.assertEqual(len(sector_rows), 36)

    def test_every_eligible_slice_in_every_frame_is_processed(self):
        label_slice = make_ring_slice()
        labels = np.zeros((2, 81, 81, 2), dtype=np.int16)
        labels[:, :, :, 0] = label_slice
        corrected, slice_rows, sector_rows = correct_label_sequence(
            labels,
            n_sectors=24,
            window_size=4,
        )
        self.assertEqual(corrected.shape, labels.shape)
        self.assertEqual(sum(row["sector_interpolated"] for row in slice_rows), 2)
        self.assertEqual(
            sum(row["status"] == "missing_myo" for row in slice_rows),
            2,
        )
        self.assertEqual(len(sector_rows), 2 * 24)

    def test_myo_is_corrected_without_lv_and_wins_intersections(self):
        label_slice = make_ring_slice()
        label_slice[label_slice == LV_LABEL] = 0
        labels = label_slice[np.newaxis, :, :, np.newaxis]
        corrected, slice_rows, sector_rows = correct_label_sequence(
            labels,
            n_sectors=24,
            window_size=5,
        )
        self.assertEqual(slice_rows[0]["sector_interpolated"], 1)
        self.assertEqual(len(sector_rows), 24)
        self.assertTrue(np.any(corrected == MYO_LABEL))

        original = np.asarray([
            [1, 3],
            [0, 0],
        ], dtype=np.int16)
        myo = np.asarray([
            [True, True],
            [False, False],
        ])
        filled_lv = np.asarray([
            [True, True],
            [False, False],
        ])
        rv = original == 1
        attached = redraw_slice_with_myo_priority(
            original,
            rv,
            myo,
            filled_lv,
        )
        self.assertEqual(attached[0, 0], MYO_LABEL)
        self.assertEqual(attached[0, 1], MYO_LABEL)

    def test_myo_cleanup_keeps_only_the_central_cavity(self):
        myo = make_ring_slice() == MYO_LABEL
        myo[40, 57] = False
        myo[4, 4] = True
        cleaned = enforce_single_myo_ring(myo, center=(40, 40))
        self.assertEqual(betti(cleaned), (1, 1))

    def test_smooths_both_myo_contours_and_fills_lv_cavity(self):
        myo = make_ring_slice() == MYO_LABEL
        myo[35:39, 58:62] = True
        smoothed_myo, filled_lv = smooth_myo_contours(
            myo,
            center=(40, 40),
            n_sectors=36,
            contour_window=7,
            pixel_spacing=(1.0, 1.0),
        )
        self.assertEqual(betti(smoothed_myo), (1, 1))
        self.assertEqual(betti(filled_lv), (1, 0))
        self.assertFalse(np.any(np.logical_and(smoothed_myo, filled_lv)))
        np.testing.assert_array_equal(
            ndimage.binary_fill_holes(smoothed_myo),
            np.logical_or(smoothed_myo, filled_lv),
        )

    def test_rv_geodesic_path_never_crosses_protected_region(self):
        start = np.zeros((15, 15), dtype=bool)
        target = np.zeros_like(start)
        protected = np.zeros_like(start)
        start[7, 2] = True
        target[7, 12] = True
        protected[:, 7] = True
        path = constrained_shortest_path(
            start,
            target,
            allowed_mask=~protected,
            max_steps=30,
        )
        self.assertIsNone(path)

    def test_rv_correction_is_disk_like_and_area_matched(self):
        rv = np.zeros((61, 61), dtype=bool)
        yy, xx = np.indices(rv.shape)
        rv[np.hypot(yy - 30, xx - 23) <= 9] = True
        rv[27:34, 35:40] = True
        rv[29:31, 31:35] = False
        target_area = int(rv.sum())
        corrected, summary = correct_rv(
            rv,
            protected_mask=np.zeros_like(rv),
            closing_radius=1,
            max_connection_distance=12,
            sdf_sigma=1.0,
            pixel_spacing=(1.0, 1.0),
        )
        self.assertTrue(summary["accepted"])
        self.assertEqual(betti(corrected), (1, 0))
        self.assertLessEqual(abs(int(corrected.sum()) - target_area), 6)

    def test_valid_rv_is_preserved_exactly(self):
        rv = np.zeros((31, 31), dtype=bool)
        yy, xx = np.indices(rv.shape)
        rv[np.hypot(yy - 15, xx - 15) <= 5] = True
        corrected, summary = correct_rv(
            rv,
            protected_mask=np.zeros_like(rv),
        )
        np.testing.assert_array_equal(corrected, rv)
        self.assertEqual(summary["status"], "already_valid")
        self.assertFalse(summary["corrected"])

    def test_small_rv_discards_remote_fragment_without_long_bridge(self):
        rv = np.zeros((41, 41), dtype=bool)
        rv[8:11, 8:11] = True
        rv[28:32, 28:32] = True
        neighbor = np.zeros_like(rv)
        neighbor[7:12, 7:12] = True
        corrected, summary = correct_rv(
            rv,
            protected_mask=np.zeros_like(rv),
            neighbor_reference=neighbor,
            small_area_threshold=30,
        )
        expected = np.zeros_like(rv)
        expected[8:11, 8:11] = True
        np.testing.assert_array_equal(corrected, expected)
        self.assertEqual(summary["status"], "small_rv_primary_component")
        self.assertEqual(betti(corrected), (1, 0))

    def test_previous_corrected_rv_is_propagated_to_current_frame(self):
        first = make_ring_slice()
        second = make_ring_slice()
        first[8:15, 34:47] = 1
        second[10:12, 38:42] = 1
        labels = np.zeros((2, 81, 81, 1), dtype=np.int16)
        labels[0, :, :, 0] = first
        labels[1, :, :, 0] = second
        corrected, slice_rows, _ = correct_label_sequence(
            labels,
            n_sectors=36,
            window_size=5,
            rv_temporal_weight=0.90,
        )
        first_area = int(np.sum(corrected[0, :, :, 0] == 1))
        second_area = int(np.sum(corrected[1, :, :, 0] == 1))
        self.assertGreaterEqual(second_area, int(0.75 * first_area))
        self.assertEqual(slice_rows[1]["rv_status"], "temporal_propagation")
        self.assertEqual(
            slice_rows[1]["rv_temporal_reference_available"],
            1,
        )
        self.assertEqual(betti(corrected[1, :, :, 0] == 1), (1, 0))

    def test_nodeo_relative_field_propagates_previous_rv_in_3d(self):
        previous_rv = np.zeros((15, 15, 5), dtype=bool)
        previous_rv[6:9, 6:9, 2] = True
        previous_field = np.zeros(previous_rv.shape + (3,), dtype=np.float32)
        current_field = np.zeros_like(previous_field)
        current_field[..., 0] = 1.0
        propagated = propagate_rv_between_nodeo_fields(
            previous_rv,
            previous_field,
            current_field,
        )
        expected = np.zeros_like(previous_rv)
        expected[5:8, 6:9, 2] = True
        np.testing.assert_array_equal(propagated, expected)

    def test_writes_before_after_gif(self):
        label_slice = make_ring_slice()
        labels = np.zeros((2, 81, 81, 1), dtype=np.int16)
        labels[0, :, :, 0] = label_slice
        labels[1, :, :, 0] = np.roll(label_slice, shift=2, axis=0)
        corrected, _, _ = correct_label_sequence(
            labels,
            n_sectors=24,
            window_size=5,
        )
        with tempfile.TemporaryDirectory() as output_dir:
            output = os.path.join(output_dir, "sector.gif")
            actual, frame_count, slice_index = save_sector_correction_gif(
                labels,
                corrected,
                output,
                slice_index=0,
                duration=0.1,
                scale=2,
            )
            self.assertEqual(actual, output)
            self.assertEqual(frame_count, 2)
            self.assertEqual(slice_index, 0)
            self.assertTrue(os.path.exists(output))
            self.assertGreater(os.path.getsize(output), 0)
            self.assertGreaterEqual(len(imageio.mimread(output)), 1)

    def test_gif_adds_fixed_column_and_optional_ground_truth(self):
        label_slice = make_ring_slice()
        labels = label_slice[np.newaxis, :, :, np.newaxis]
        fixed_frames = np.ones_like(labels, dtype=np.float32)
        fixed_labels = labels.copy()
        with tempfile.TemporaryDirectory() as output_dir:
            output = os.path.join(output_dir, "three_columns.gif")
            save_sector_correction_gif(
                labels,
                labels,
                output,
                slice_index=0,
                background_frames=fixed_frames,
                fixed_frames=fixed_frames,
                fixed_labels=fixed_labels,
                duration=0.1,
                scale=2,
            )
            frame = imageio.mimread(output)[0]
            self.assertGreater(frame.shape[1], 3 * labels.shape[1])


if __name__ == "__main__":
    unittest.main()
