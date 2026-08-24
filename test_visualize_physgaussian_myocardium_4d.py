import os
import tempfile
import unittest

import imageio.v2 as imageio
import nibabel as nib
import numpy as np

from VisualizePhysGaussianMyocardium4D import (
    load_physgaussian_visualization_data,
    resolve_myo_slice,
    save_physgaussian_before_after_gifs,
)


class PhysGaussianMyocardiumVisualizationTests(unittest.TestCase):
    def test_writes_two_matched_myo_overlay_gifs(self):
        with tempfile.TemporaryDirectory() as directory:
            sequence_path = os.path.join(directory, "patient_sequence.npz")
            result_dir = os.path.join(directory, "pointode")
            reconstruction_dir = os.path.join(directory, "physgaussian")
            os.makedirs(result_dir)
            os.makedirs(reconstruction_dir)

            shape = (12, 14, 5)
            rng = np.random.default_rng(7)
            sequence = rng.normal(size=(3,) + shape).astype(np.float32)
            labels = np.zeros((3,) + shape, dtype=np.int16)
            labels[0, 2:10, 3:11, 3] = 2
            labels[0, 5:7, 6:8, 3] = 3
            labels[2, 3:9, 4:10, 3] = 2
            np.savez_compressed(
                sequence_path,
                sequence=sequence,
                labels=labels,
                label_available=np.asarray([True, False, True]),
                ed_frame_index0=np.asarray(0, dtype=np.int32),
                es_frame_index0=np.asarray(2, dtype=np.int32),
                patient_id=np.asarray("patient_test"),
            )

            states = rng.uniform(-1, 1, size=(3, 32, 3)).astype(np.float32)
            np.savez_compressed(
                os.path.join(result_dir, "pointcloud_trajectory.npz"),
                states=states,
                selected_frame_indices=np.asarray([0, 1, 2], dtype=np.int32),
                frame_times=np.asarray([0, 1, 2], dtype=np.float32),
                spatial_shape=np.asarray(shape, dtype=np.int32),
                voxel_spacing=np.asarray([1.5, 1.5, 5.0], dtype=np.float32),
            )
            propagated = np.zeros((2,) + shape, dtype=np.int16)
            propagated[0, 2:10, 4:12, 3] = 2
            propagated[0, 1:3, 1:3, 3] = 1
            propagated[1, 1:3, 1:3, 3] = 2
            nib.save(
                nib.Nifti1Image(propagated, np.eye(4)),
                os.path.join(result_dir, "warped_labels_sequence.nii.gz"),
            )

            corrected = np.zeros((3,) + shape, dtype=np.uint8)
            corrected[:, 3:9, 4:10, 3] = 1
            nib.save(
                nib.Nifti1Image(corrected, np.eye(4)),
                os.path.join(reconstruction_dir, "corrected_myo_sequence.nii.gz"),
            )

            data = load_physgaussian_visualization_data(
                sequence_path, result_dir, reconstruction_dir
            )
            # Available ES ground truth replaces the deliberately wrong propagated ES.
            self.assertTrue(data["before_myo"][2, 4, 5, 3])
            self.assertFalse(data["before_myo"][2, 1, 1, 3])
            axis, slice_index = resolve_myo_slice(data)
            self.assertEqual((axis, slice_index), (2, 3))

            summary = save_physgaussian_before_after_gifs(
                sequence_path, result_dir, reconstruction_dir, duration=0.02
            )
            self.assertEqual(summary["frame_count"], 3)
            self.assertEqual(summary["slice_index"], 3)
            self.assertTrue(os.path.isfile(summary["before_output"]))
            self.assertTrue(os.path.isfile(summary["after_output"]))
            self.assertEqual(len(imageio.mimread(summary["before_output"])), 3)
            self.assertEqual(len(imageio.mimread(summary["after_output"])), 3)


if __name__ == "__main__":
    unittest.main()
