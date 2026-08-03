import argparse
import csv
import os
import tempfile
import unittest

import nibabel as nib
import numpy as np

from EvaluatePointODEAblation import evaluate


class EvaluatePointODEAblationTests(unittest.TestCase):
    def test_shared_ablation_evaluator_writes_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            shape = (16, 16, 2)
            labels = np.zeros((2,) + shape, dtype=np.int16)
            labels[:, 3:8, 3:8, 1] = 1
            labels[:, 8:12, 7:11, 1] = 2
            labels[:, 9:11, 8:10, 1] = 3
            sequence_path = os.path.join(directory, "patient999_sequence.npz")
            np.savez_compressed(
                sequence_path,
                sequence=np.zeros((2,) + shape, dtype=np.float32),
                labels=labels,
                label_available=np.asarray([True, True]),
                voxel_spacing=np.asarray([1.5, 1.5, 5.0]),
                patient_id=np.asarray("patient999"),
            )
            raw_dir = os.path.join(directory, "raw")
            os.makedirs(raw_dir)
            np.savetxt(
                os.path.join(raw_dir, "selected_frame_indices.txt"),
                np.asarray([0, 1]),
                fmt="%d",
            )
            raw = labels[1:]
            raw_path = os.path.join(raw_dir, "warped_labels_sequence.nii.gz")
            nib.save(nib.Nifti1Image(raw, np.eye(4)), raw_path)
            np.save(
                os.path.join(raw_dir, "labelled_slice_mask.npy"),
                np.asarray([False, True]),
            )
            output_dir = os.path.join(directory, "evaluation")
            config = argparse.Namespace(
                sequence_npz=sequence_path,
                raw_result_dir=raw_dir,
                scenarios=[("raw", raw_path)],
                output_dir=output_dir,
                slice_mask=None,
                eval_labels=[1, 2, 3],
                min_rv_myo_contact_pixels=1,
            )

            summary_path, per_label_path = evaluate(config)

            self.assertTrue(os.path.exists(summary_path))
            self.assertTrue(os.path.exists(per_label_path))
            with open(summary_path, newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["scenario"], "raw")
            self.assertAlmostEqual(float(rows[0]["mean_dice"]), 1.0)


if __name__ == "__main__":
    unittest.main()
