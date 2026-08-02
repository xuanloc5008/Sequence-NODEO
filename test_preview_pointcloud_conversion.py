import json
import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from PreviewPointCloudConversion import (
    load_cropped_frame,
    preview_conversion,
    write_point_cloud_ply,
)


class PointCloudPreviewTests(unittest.TestCase):
    def test_auto_slice_uses_largest_available_label_area(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "patient_test_sequence.npz")
            sequence = np.zeros((2, 6, 7, 4), dtype=np.float32)
            labels = np.zeros_like(sequence, dtype=np.int16)
            labels[0, 1:5, 2:6, 3] = 2
            labels[0, 2:4, 3:5, 1] = 2
            np.savez_compressed(
                path,
                sequence=sequence,
                labels=labels,
                label_available=np.asarray([True, False]),
                patient_id="patient_test",
            )
            frame, frame_labels, metadata = load_cropped_frame(
                path, frame_index=0, registration_dim=2
            )
            self.assertEqual(frame.shape, (6, 7))
            self.assertEqual(frame_labels.shape, (6, 7))
            self.assertEqual(metadata["slice_index"], 3)

    def test_ascii_ply_contains_point_features_and_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "cloud.ply")
            write_point_cloud_ply(
                path,
                np.asarray([[-1.0, -1.0], [1.0, 1.0]], dtype=np.float32),
                np.asarray([[0.2, 0.3], [0.8, 0.9]], dtype=np.float32),
                np.asarray([0, 3], dtype=np.int16),
            )
            with open(path) as stream:
                text = stream.read()
            self.assertIn("element vertex 2", text)
            self.assertIn("property float gradient", text)
            self.assertTrue(text.rstrip().endswith("1.00000000 1.00000000 0.00000000 0.80000001 0.89999998 3"))

    def test_preview_command_writes_all_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            input_path = os.path.join(directory, "patient_test_sequence.npz")
            output_dir = os.path.join(directory, "output")
            sequence = np.random.default_rng(0).normal(size=(1, 8, 9, 3)).astype(np.float32)
            np.savez_compressed(
                input_path,
                sequence=sequence,
                patient_id="patient_test",
                label_available=np.asarray([False]),
            )
            outputs = preview_conversion(SimpleNamespace(
                sequence_npz=input_path,
                output_dir=output_dir,
                frame_index=0,
                registration_dim=2,
                slice_index=1,
                num_points=20,
                point_sampling="uniform",
                retain_label_points=False,
                max_plot_points=100,
                seed=0,
            ))
            self.assertTrue(all(os.path.exists(path) for path in outputs))
            with open(outputs[-1]) as stream:
                metadata = json.load(stream)
            self.assertEqual(metadata["number_of_points"], 20)
            self.assertEqual(metadata["slice_index"], 1)


if __name__ == "__main__":
    unittest.main()
