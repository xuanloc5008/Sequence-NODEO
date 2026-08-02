import os
import tempfile
import unittest

import imageio.v2 as imageio
import numpy as np

from VisualizePointCloudSequence4D import (
    convert_preprocessed_sequence_to_clouds,
    save_observed_pointcloud_animation,
)


class ObservedPointCloudSequenceVisualizationTests(unittest.TestCase):
    def _write_sequence(self, directory):
        path = os.path.join(directory, "patient_test_sequence.npz")
        sequence = np.random.default_rng(3).normal(size=(3, 9, 10, 4)).astype(np.float32)
        labels = np.zeros(sequence.shape, dtype=np.int16)
        labels[0, 2:7, 3:8, 2] = 3
        np.savez_compressed(
            path,
            sequence=sequence,
            labels=labels,
            label_available=np.asarray([True, False, False]),
            patient_id="patient_test",
            voxel_spacing=np.asarray([1.5, 1.5, 5.0]),
            ed_frame_index0=0,
            es_frame_index0=1,
        )
        return path

    def test_converts_every_volume_with_registration_sampling(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_sequence(directory)

            sequence, _, available, clouds, metadata = convert_preprocessed_sequence_to_clouds(
                path, registration_dim=3, num_points=40, sampling="gradient", seed=2
            )

            self.assertEqual(sequence.shape, (3, 9, 10, 4))
            self.assertEqual(len(clouds), 3)
            self.assertTrue(all(cloud["points"].shape == (40, 3) for cloud in clouds))
            self.assertIsNotNone(clouds[0]["labels"])
            self.assertIsNone(clouds[1]["labels"])
            self.assertEqual(metadata["registration_dim"], 3)
            self.assertEqual(np.flatnonzero(available).tolist(), [0])

    def test_writes_observed_cloud_gif_for_all_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_sequence(directory)
            output = os.path.join(directory, "cloud_motion.gif")

            summary = save_observed_pointcloud_animation(
                path, output, registration_dim=3, num_points=35,
                sampling="uniform", duration=0.05, point_size=5.0,
            )

            self.assertTrue(os.path.exists(output))
            self.assertEqual(summary["frame_count"], 3)
            self.assertEqual(summary["point_count"], 35)
            self.assertEqual(len(imageio.mimread(output)), 3)


if __name__ == "__main__":
    unittest.main()
