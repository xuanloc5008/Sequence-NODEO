import os
import tempfile
import unittest

import numpy as np

from GaussianSplattingCorrection import topology_error_score
from SectorCorrectNODEOLabels import topology_metrics
from TopologyConstrainedGaussianSplatting import (
    apply_gaussian_to_direction_result,
    correct_gaussian_sequence,
    correct_gaussian_slice,
    dense_gaussian_label_probabilities,
)
from Utils import save_nii


def cardiac_slice(shape=(48, 48), fragmented=False):
    xx, yy = np.indices(shape)
    epi = (xx - 24) ** 2 + (yy - 24) ** 2 <= 11 ** 2
    lv = (xx - 24) ** 2 + (yy - 24) ** 2 <= 6 ** 2
    myo = np.logical_and(epi, ~lv)
    rv = (xx - 24) ** 2 + (yy - 10) ** 2 <= 6 ** 2
    output = np.zeros(shape, dtype=np.int16)
    output[rv] = 1
    output[lv] = 3
    output[myo] = 2
    if fragmented:
        output[5:7, 39:41] = 1
        output[39:41, 39:41] = 2
    return output


class TopologyConstrainedGaussianSplattingTests(unittest.TestCase):
    def test_dense_splat_probabilities_are_normalized(self):
        labels = cardiac_slice()
        probabilities = dense_gaussian_label_probabilities(labels, sigma=0.9)

        self.assertEqual(probabilities.shape, labels.shape + (4,))
        np.testing.assert_allclose(probabilities.sum(axis=-1), 1.0, atol=1e-6)

    def test_invalid_fragments_are_removed_only_with_topology_improvement(self):
        labels = cardiac_slice(fragmented=True)
        before_score = topology_error_score(topology_metrics(labels))

        corrected, probabilities, row = correct_gaussian_slice(labels)
        after_score = topology_error_score(topology_metrics(corrected))

        self.assertGreater(before_score, 0)
        self.assertLess(after_score, before_score)
        self.assertEqual(row["status"], "topology_improved")
        self.assertLessEqual(row["max_volume_change"], 0.25)
        self.assertEqual(probabilities.shape, labels.shape + (4,))

    def test_anchor_frames_are_never_changed(self):
        labels = np.stack([
            np.stack([cardiac_slice(fragmented=True)] * 2, axis=-1),
            np.stack([cardiac_slice(fragmented=True)] * 2, axis=-1),
            np.stack([cardiac_slice(fragmented=True)] * 2, axis=-1),
        ])

        corrected, probabilities, rows = correct_gaussian_sequence(
            labels, anchor_indices=(0, 2)
        )

        np.testing.assert_array_equal(corrected[0], labels[0])
        np.testing.assert_array_equal(corrected[2], labels[2])
        self.assertTrue(all(row["status"] == "anchor_preserved" for row in rows if row["is_anchor"]))
        self.assertEqual(probabilities.shape, labels.shape + (4,))

    def test_disallowed_source_slices_are_skipped_and_remain_background(self):
        volume = np.stack([cardiac_slice()] * 3, axis=-1)
        labels = np.stack([volume, volume])

        corrected, probabilities, rows = correct_gaussian_sequence(
            labels,
            anchor_indices=(0,),
            allowed_slices=np.asarray([False, True, False]),
        )

        self.assertFalse(np.any(corrected[:, :, :, 0]))
        self.assertFalse(np.any(corrected[:, :, :, 2]))
        self.assertTrue(np.any(corrected[:, :, :, 1]))
        np.testing.assert_array_equal(probabilities[:, :, :, 0, 0], 1.0)
        self.assertTrue(all(row["slice_index"] == 1 for row in rows))

    def test_one_direction_postprocess_anchors_only_the_source(self):
        with tempfile.TemporaryDirectory() as directory:
            shape = (48, 48, 2)
            clean = np.stack([cardiac_slice()] * shape[2], axis=-1)
            fragmented = np.stack([cardiac_slice(fragmented=True)] * shape[2], axis=-1)
            labels = np.stack([clean, clean, clean])
            sequence = np.zeros((3,) + shape, dtype=np.float32)
            sequence_npz = os.path.join(directory, "patient777_sequence.npz")
            np.savez_compressed(
                sequence_npz,
                sequence=sequence,
                patient_id=np.asarray("patient777"),
                ed_frame_index0=np.asarray(0),
                es_frame_index0=np.asarray(2),
                voxel_spacing=np.asarray([1.5, 1.5, 5.0]),
                labels=labels,
                label_available=np.asarray([True, False, True]),
            )
            result_dir = os.path.join(directory, "ed_to_es")
            os.makedirs(result_dir)
            np.savetxt(
                os.path.join(result_dir, "selected_frame_indices.txt"),
                [0, 1, 2], fmt="%d",
            )
            save_nii(
                np.stack([fragmented, fragmented]),
                os.path.join(result_dir, "warped_labels_sequence.nii.gz"),
            )
            output_dir = os.path.join(directory, "gaussian")

            result = apply_gaussian_to_direction_result(
                sequence_npz,
                result_dir,
                output_dir,
                save_gif=False,
                save_pointcloud_gif=False,
            )

            self.assertEqual(result["corrected_labels"].shape, (2,) + shape)
            self.assertTrue(os.path.exists(result["corrected_path"]))
            self.assertTrue(os.path.exists(result["metrics_path"]))
            self.assertEqual(len(result["metric_rows"]), 3)
            source_rows = [row for row in result["rows"] if row["frame_index"] == 0]
            es_rows = [row for row in result["rows"] if row["original_frame_index"] == 2]
            self.assertTrue(all(row["is_anchor"] == 1 for row in source_rows))
            self.assertTrue(all(row["is_anchor"] == 0 for row in es_rows))
            self.assertTrue(any(row["topology_score_after"] < row["topology_score_before"] for row in es_rows))


if __name__ == "__main__":
    unittest.main()
