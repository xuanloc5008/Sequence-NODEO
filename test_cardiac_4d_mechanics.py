import argparse
import csv
import os
import tempfile
import unittest

import nibabel as nib
import numpy as np

from Cardiac4DMechanics import analyze


class Cardiac4DMechanicsTests(unittest.TestCase):
    def test_closed_affine_cycle_produces_peak_and_zero_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            shape = (24, 24, 5)
            spacing = np.asarray([1.0, 1.0, 2.0], dtype=np.float32)
            x, y, z = np.meshgrid(
                np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]),
                indexing="ij",
            )
            label = np.zeros(shape, dtype=np.int16)
            active_z = np.logical_and(z >= 1, z <= 3)
            lv_radius = np.sqrt((x - 15.0) ** 2 + (y - 12.0) ** 2)
            rv_radius = np.sqrt((x - 7.0) ** 2 + (y - 12.0) ** 2)
            label[np.logical_and(active_z, lv_radius <= 3.0)] = 3
            label[np.logical_and(active_z, np.logical_and(lv_radius > 3.0, lv_radius <= 6.0))] = 2
            label[np.logical_and(active_z, rv_radius <= 3.5)] = 1

            sequence_path = os.path.join(directory, "patient999_sequence.npz")
            labels = np.stack([label, label], axis=0)
            np.savez_compressed(
                sequence_path,
                sequence=np.zeros((2,) + shape, dtype=np.float32),
                labels=labels,
                label_available=np.asarray([True, True]),
                voxel_spacing=spacing,
                ed_frame_index0=np.asarray(0, dtype=np.int32),
                es_frame_index0=np.asarray(1, dtype=np.int32),
                patient_id=np.asarray("patient999"),
            )

            voxel = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float64)
            normalized = 2.0 * voxel / (np.asarray(shape) - 1.0) - 1.0
            physical = voxel * spacing
            center = np.asarray([15.0, 12.0, 2.0]) * spacing
            contracted = center + (physical - center) * np.asarray([0.90, 0.90, 1.0])
            contracted_normalized = (
                2.0 * contracted / (spacing * (np.asarray(shape) - 1.0)) - 1.0
            )
            states = np.stack([normalized, contracted_normalized, normalized], axis=0)
            result_dir = os.path.join(directory, "result")
            os.makedirs(result_dir)
            np.savez_compressed(
                os.path.join(result_dir, "pointcloud_trajectory.npz"),
                source_points=normalized.astype(np.float32),
                states=states.astype(np.float32),
                selected_frame_indices=np.asarray([0, 1, 0], dtype=np.int32),
                spatial_shape=np.asarray(shape, dtype=np.int32),
                voxel_spacing=spacing,
            )
            nib.save(
                nib.Nifti1Image(np.stack([label, label], axis=0), np.eye(4)),
                os.path.join(result_dir, "warped_labels_sequence.nii.gz"),
            )
            output_dir = os.path.join(directory, "mechanics")
            config = argparse.Namespace(
                sequence_npz=sequence_path,
                result_dir=result_dir,
                label_path=None,
                output_dir=output_dir,
                rv_label=1,
                myo_label=2,
                lv_label=3,
                myo_neighbors=16,
                rv_neighbors=12,
                material_neighbors=1,
                material_support_sigma_mm=5.0,
                max_myo_points=0,
                max_rv_points=0,
                seed=0,
                regularization=1e-4,
                rv_surface_distance_mm=2.5,
                label_distance_sigma_mm=2.5,
                min_confidence=0.01,
                peak_samples=101,
                allow_open_cycle=False,
                no_plot=True,
            )
            summary = analyze(config)

            self.assertTrue(summary["closure"]["closed_cycle"])
            self.assertLess(summary["closure"]["point_closure_mean_mm"], 1e-5)
            with open(os.path.join(output_dir, "time_to_peak.csv"), newline="") as stream:
                peaks = list(csv.DictReader(stream))
            circumferential = [
                row for row in peaks
                if row["structure"] == "MYO" and row["metric"] == "circumferential_strain"
            ]
            self.assertTrue(circumferential)
            self.assertTrue(all(int(row["nearest_local_index"]) == 1 for row in circumferential))
            self.assertTrue(all(float(row["peak_value"]) < 0.0 for row in circumferential))


if __name__ == "__main__":
    unittest.main()
