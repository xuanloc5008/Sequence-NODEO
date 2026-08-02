import os
import tempfile
import unittest

import imageio.v2 as imageio
import numpy as np

from VisualizePreprocessedSequence4D import (
    load_preprocessed_sequence,
    resolve_orthogonal_slices,
    save_preprocessed_sequence_visualization,
)


class PreprocessedSequence4DVisualizationTests(unittest.TestCase):
    def test_auto_slices_follow_largest_label_cross_sections(self):
        sequence = np.zeros((3, 7, 8, 5), dtype=np.float32)
        labels = np.zeros_like(sequence, dtype=np.int16)
        labels[0, 4, 1:7, 1:5] = 3
        labels[0, 1:6, 5, 1:5] = 2
        labels[0, 1:6, 1:7, 3] = 1

        slices = resolve_orthogonal_slices(
            sequence, labels, np.asarray([True, False, False])
        )

        self.assertEqual(slices, (4, 5, 3))

    def test_visualization_writes_all_preprocessed_time_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            input_path = os.path.join(directory, "patient_test_sequence.npz")
            output_path = os.path.join(directory, "patient_test_4d.gif")
            rng = np.random.default_rng(1)
            sequence = rng.normal(size=(4, 10, 11, 4)).astype(np.float32)
            labels = np.zeros(sequence.shape, dtype=np.int16)
            labels[0, 3:7, 4:8, 2] = 3
            np.savez_compressed(
                input_path,
                sequence=sequence,
                labels=labels,
                label_available=np.asarray([True, False, False, False]),
                patient_id="patient_test",
                voxel_spacing=np.asarray([1.5, 1.5, 5.0], dtype=np.float32),
                ed_frame_index0=0,
                es_frame_index0=2,
            )

            summary = save_preprocessed_sequence_visualization(
                input_path, output_path, duration=0.05
            )

            self.assertTrue(os.path.exists(output_path))
            self.assertEqual(summary["frame_count"], 4)
            self.assertEqual(summary["spatial_shape"], (10, 11, 4))
            self.assertEqual(summary["label_frames"], [0])
            self.assertEqual(len(imageio.mimread(output_path)), 4)

    def test_loads_2d_time_sequence_without_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            input_path = os.path.join(directory, "sequence.npz")
            np.savez_compressed(input_path, sequence=np.zeros((2, 8, 9), dtype=np.float32))

            sequence, labels, available, metadata = load_preprocessed_sequence(input_path)

            self.assertEqual(sequence.shape, (2, 8, 9))
            self.assertIsNone(labels)
            self.assertFalse(np.any(available))
            self.assertEqual(metadata["patient_id"], "unknown")


if __name__ == "__main__":
    unittest.main()
