import os
import tempfile
import unittest

import imageio.v2 as imageio
import numpy as np

from Utils import save_nii
from PointCloudSequentialRegistration import (
    build_parser as build_pointcloud_parser,
    save_final_label_propagation_gif,
)
from VisualizePointCloud4D import (
    load_final_visualization_data,
    resolve_slice_index,
    save_pointcloud_4d_visualization,
)


class PointCloud4DVisualizationTests(unittest.TestCase):
    def test_2d_result_writes_one_gif_frame_per_time_point(self):
        with tempfile.TemporaryDirectory() as directory:
            shape = (18, 20)
            yy, xx = np.indices(shape)
            labels = []
            for local_index in range(1, 4):
                target = (yy + xx + local_index).astype(np.float32)
                predicted = target + local_index * (xx > 10)
                label = np.zeros(shape, dtype=np.int16)
                label[(yy - 9) ** 2 + (xx - (8 + local_index)) ** 2 < 16] = 3
                labels.append(label)
                save_nii(target, os.path.join(directory, "fixed_t%03d.nii.gz" % local_index))
                save_nii(predicted, os.path.join(directory, "corrected_t%03d.nii.gz" % local_index))
            save_nii(np.stack(labels), os.path.join(directory, "gaussian_labels_sequence.nii.gz"))
            np.savetxt(
                os.path.join(directory, "selected_frame_indices.txt"),
                np.asarray([0, 2, 4, 6]),
                fmt="%d",
            )

            output = os.path.join(directory, "comparison.gif")
            result = save_pointcloud_4d_visualization(directory, output, duration=0.05)

            self.assertTrue(os.path.exists(output))
            self.assertEqual(result[1:], (3, None, "corrected", "gaussian"))
            self.assertEqual(len(imageio.mimread(output)), 3)

    def test_3d_auto_slice_uses_largest_propagated_label_area(self):
        labels = np.zeros((2, 7, 8, 5), dtype=np.int16)
        labels[:, 1:6, 1:7, 3] = 2
        labels[:, 2:4, 2:5, 1] = 3

        axis, slice_index = resolve_slice_index(labels, labels.shape[1:], slice_axis="z")

        self.assertEqual(axis, 2)
        self.assertEqual(slice_index, 3)

    def test_auto_sources_fall_back_to_warped_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            for local_index in range(1, 3):
                frame = np.full((8, 9), local_index, dtype=np.float32)
                save_nii(frame, os.path.join(directory, "fixed_t%03d.nii.gz" % local_index))
                save_nii(frame, os.path.join(directory, "warped_t%03d.nii.gz" % local_index))
            save_nii(
                np.zeros((2, 8, 9), dtype=np.int16),
                os.path.join(directory, "warped_labels_sequence.nii.gz"),
            )

            data = load_final_visualization_data(directory)

            self.assertEqual(data["predicted_name"], "warped")
            self.assertEqual(data["label_name"], "propagated")
            self.assertEqual(data["predicted"].shape, (2, 8, 9))

    def test_registration_automatically_writes_final_label_gif(self):
        with tempfile.TemporaryDirectory() as directory:
            for local_index in range(1, 3):
                target = np.full((9, 10), local_index, dtype=np.float32)
                predicted = target + 0.2
                save_nii(target, os.path.join(directory, "fixed_t%03d.nii.gz" % local_index))
                save_nii(predicted, os.path.join(directory, "warped_t%03d.nii.gz" % local_index))
            propagated = np.zeros((2, 9, 10), dtype=np.int16)
            propagated[:, 2:7, 3:8] = 3
            save_nii(propagated, os.path.join(directory, "warped_labels_sequence.nii.gz"))
            np.savetxt(
                os.path.join(directory, "selected_frame_indices.txt"),
                np.asarray([0, 1, 2]),
                fmt="%d",
            )
            config = build_pointcloud_parser().parse_args([])

            output = save_final_label_propagation_gif(config, directory)

            self.assertEqual(output, os.path.join(directory, "final_label_propagation.gif"))
            self.assertTrue(os.path.exists(output))
            self.assertEqual(len(imageio.mimread(output)), 2)
            pointcloud_output = os.path.join(
                directory, "final_pointcloud_label_propagation.gif"
            )
            self.assertTrue(os.path.exists(pointcloud_output))
            self.assertEqual(len(imageio.mimread(pointcloud_output)), 2)

    def test_final_gif_can_be_disabled(self):
        config = build_pointcloud_parser().parse_args(["--no_final_gif"])
        self.assertFalse(config.save_final_gif)


if __name__ == "__main__":
    unittest.main()
