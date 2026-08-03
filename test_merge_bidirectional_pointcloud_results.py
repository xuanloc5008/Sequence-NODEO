import csv
import os
import tempfile
import unittest

import imageio.v2 as imageio
import nibabel as nib
import numpy as np

from MergeBidirectionalPointCloudResults import (
    cyclic_interval,
    merge_bidirectional_results,
)
from Utils import save_nii


class MergeBidirectionalPointCloudResultsTests(unittest.TestCase):
    @staticmethod
    def _labels(frame_count, shape):
        labels = np.zeros((frame_count,) + shape, dtype=np.int16)
        xx, yy, zz = np.indices(shape)
        for frame in range(frame_count):
            shift = frame % 2
            labels[frame][(xx - (3 + shift)) ** 2 + (yy - 3) ** 2 <= 4] = 3
            labels[frame][(xx - (3 + shift)) ** 2 + (yy - 3) ** 2 == 5] = 2
            labels[frame][(xx - 6) ** 2 + (yy - (5 - shift)) ** 2 <= 2] = 1
        return labels

    @staticmethod
    def _write_direction(directory, selected, sequence, labels, offset):
        os.makedirs(directory, exist_ok=True)
        np.savetxt(
            os.path.join(directory, "selected_frame_indices.txt"),
            np.asarray(selected, dtype=np.int32),
            fmt="%d",
        )
        propagated = []
        for local_index, frame_index in enumerate(selected[1:], start=1):
            save_nii(
                sequence[frame_index] + offset,
                os.path.join(directory, "warped_t%03d.nii.gz" % local_index),
            )
            propagated.append(labels[frame_index])
        save_nii(
            np.stack(propagated, axis=0),
            os.path.join(directory, "warped_labels_sequence.nii.gz"),
        )
        feature_fields = [
            "frame", "homology_dimension", "feature_count", "essential_count",
            "total_persistence", "max_persistence", "persistence_entropy",
            "bottleneck_to_previous", "bottleneck_to_source", "bottleneck_to_target",
        ]
        with open(
                os.path.join(directory, "pointcloud_topology_features.csv"),
                "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=feature_fields)
            writer.writeheader()
            for local_frame in range(len(selected)):
                writer.writerow({
                    "frame": local_frame,
                    "homology_dimension": 0,
                    "feature_count": 4,
                    "essential_count": 1,
                    "total_persistence": 0.1,
                    "max_persistence": 0.1,
                    "persistence_entropy": 0.0,
                    "bottleneck_to_previous": 0.0,
                    "bottleneck_to_source": 0.01 * local_frame,
                    "bottleneck_to_target": 0.02 * local_frame,
                })
        with open(
                os.path.join(directory, "pointcloud_topology_uncertainty.csv"),
                "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["frame", "uncertainty_score"])
            writer.writeheader()
            for local_frame in range(len(selected)):
                writer.writerow({"frame": local_frame, "uncertainty_score": 0.1 * local_frame})

    def test_cyclic_interval_wraps_forward(self):
        np.testing.assert_array_equal(cyclic_interval(4, 1, 6), [4, 5, 0, 1])

    def test_merge_uses_ground_truth_anchors_and_directional_interiors(self):
        with tempfile.TemporaryDirectory() as directory:
            frame_count = 6
            shape = (9, 9, 3)
            sequence = np.stack([
                np.full(shape, frame, dtype=np.float32) for frame in range(frame_count)
            ])
            labels = self._labels(frame_count, shape)
            available = np.zeros(frame_count, dtype=bool)
            available[[0, 2]] = True
            sequence_npz = os.path.join(directory, "patient999_sequence.npz")
            np.savez_compressed(
                sequence_npz,
                sequence=sequence,
                patient_id=np.asarray("patient999"),
                ed_frame_index0=np.asarray(0, dtype=np.int32),
                es_frame_index0=np.asarray(2, dtype=np.int32),
                voxel_spacing=np.asarray([1.5, 1.5, 5.0], dtype=np.float32),
                labels=labels,
                label_available=available,
            )

            ed_dir = os.path.join(directory, "ed_to_es", "patient999")
            es_dir = os.path.join(directory, "es_to_ed", "patient999")
            self._write_direction(ed_dir, [0, 1, 2], sequence, labels, offset=10.0)
            self._write_direction(es_dir, [2, 3, 4, 5, 0], sequence, labels, offset=20.0)
            output_dir = os.path.join(directory, "merged")

            result = merge_bidirectional_results(
                sequence_npz,
                ed_dir,
                es_dir,
                output_dir,
                save_gif=True,
                gif_duration=0.02,
            )

            np.testing.assert_array_equal(result["propagated_labels"][0], labels[0])
            np.testing.assert_array_equal(result["propagated_labels"][2], labels[2])
            np.testing.assert_allclose(result["predicted"][0], sequence[0])
            np.testing.assert_allclose(result["predicted"][2], sequence[2])
            np.testing.assert_allclose(result["predicted"][1], sequence[1] + 10.0)
            np.testing.assert_allclose(result["predicted"][3:], sequence[3:] + 20.0)

            self.assertEqual(
                [row["direction"] for row in result["manifest"]],
                ["anchor", "ED_to_ES", "anchor", "ES_to_ED", "ES_to_ED", "ES_to_ED"],
            )
            self.assertEqual(len(result["endpoint_metrics"]), 6)
            self.assertEqual(len(result["transition_metrics"]), frame_count * 3)
            self.assertEqual(len(result["topology_metrics"]), frame_count)
            for filename in (
                    "merged_target_sequence.nii.gz",
                    "merged_predicted_sequence.nii.gz",
                    "merged_labels_sequence.nii.gz",
                    "merge_manifest.csv",
                    "endpoint_metrics.csv",
                    "temporal_transition_qc.csv",
                    "topology_qc.csv",
                    "merged_pointcloud_topology_features.csv",
                    "merged_pointcloud_topology_uncertainty.csv",
                    "bidirectional_label_propagation.gif",
                    "gaussian_topology_corrected_labels_sequence.nii.gz",
                    "final_labels_sequence.nii.gz",
                    "gaussian_label_probabilities.npz",
                    "gaussian_splat_topology_metrics.csv",
                    "gaussian_temporal_transition_qc.csv",
                    "gaussian_topology_qc.csv",
                    "bidirectional_gaussian_label_propagation.gif"):
                self.assertTrue(os.path.exists(os.path.join(output_dir, filename)), filename)
            self.assertEqual(
                len(imageio.mimread(os.path.join(output_dir, "bidirectional_label_propagation.gif"))),
                frame_count,
            )
            self.assertEqual(
                len(imageio.mimread(os.path.join(
                    output_dir, "bidirectional_gaussian_label_propagation.gif"
                ))),
                frame_count,
            )
            np.testing.assert_array_equal(result["gaussian_labels"][0], labels[0])
            np.testing.assert_array_equal(result["gaussian_labels"][2], labels[2])

            merged = nib.load(
                os.path.join(output_dir, "merged_labels_sequence.nii.gz")
            ).get_fdata()
            self.assertEqual(merged.shape, (frame_count,) + shape)
            with open(os.path.join(output_dir, "merge_manifest.csv"), newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["role"], "anchor_ed")
            self.assertEqual(rows[2]["role"], "anchor_es")
            with open(
                    os.path.join(output_dir, "merged_pointcloud_topology_uncertainty.csv"),
                    newline="") as stream:
                topology_rows = list(csv.DictReader(stream))
            self.assertEqual(topology_rows[0]["direction"], "ED_to_ES")
            self.assertEqual(topology_rows[0]["local_frame"], "0")
            self.assertEqual(topology_rows[2]["direction"], "ES_to_ED")
            self.assertEqual(topology_rows[2]["local_frame"], "0")

            raw_output_dir = os.path.join(directory, "merged_raw")
            raw_result = merge_bidirectional_results(
                sequence_npz,
                ed_dir,
                es_dir,
                raw_output_dir,
                save_gif=False,
                gaussian_splatting=False,
            )
            final_raw = nib.load(
                os.path.join(raw_output_dir, "final_labels_sequence.nii.gz")
            ).get_fdata().astype(np.int16)
            np.testing.assert_array_equal(final_raw, raw_result["propagated_labels"])
            self.assertIsNone(raw_result["gaussian_labels"])

    def test_merge_rejects_non_forward_direction(self):
        with tempfile.TemporaryDirectory() as directory:
            frame_count = 4
            shape = (7, 7, 2)
            sequence = np.zeros((frame_count,) + shape, dtype=np.float32)
            labels = self._labels(frame_count, shape)
            available = np.asarray([True, False, True, False])
            sequence_npz = os.path.join(directory, "patient998_sequence.npz")
            np.savez_compressed(
                sequence_npz,
                sequence=sequence,
                patient_id=np.asarray("patient998"),
                ed_frame_index0=np.asarray(0),
                es_frame_index0=np.asarray(2),
                labels=labels,
                label_available=available,
            )
            ed_dir = os.path.join(directory, "ed")
            es_dir = os.path.join(directory, "es")
            self._write_direction(ed_dir, [0, 2], sequence, labels, offset=0.0)
            self._write_direction(es_dir, [2, 3, 0], sequence, labels, offset=0.0)

            with self.assertRaisesRegex(ValueError, "ED->ES selected indices"):
                merge_bidirectional_results(
                    sequence_npz, ed_dir, es_dir, os.path.join(directory, "merged"), save_gif=False
                )


if __name__ == "__main__":
    unittest.main()
