import os
import tempfile
import unittest

import cv2
import numpy as np

from research.feature_extraction import FEATURE_COLUMNS, extract_features


class FeatureExtractionTest(unittest.TestCase):
    def test_extracts_requested_feature_columns(self):
        with tempfile.TemporaryDirectory(dir=".") as temp_dir:
            image_path = os.path.join(temp_dir, "leaf.png")
            image = np.zeros((2, 2, 3), dtype=np.uint8)
            image[0, 0] = [10, 20, 30]
            image[0, 1] = [40, 60, 80]
            cv2.imwrite(image_path, image)

            features = extract_features(image_path)

        self.assertEqual(list(features.keys()), FEATURE_COLUMNS)
        self.assertEqual(features["B_mean"], 25.0)
        self.assertEqual(features["G_mean"], 40.0)
        self.assertEqual(features["R_mean"], 55.0)
        self.assertEqual(features["B_min"], 10.0)
        self.assertEqual(features["B_max"], 40.0)
        self.assertEqual(features["G_min"], 20.0)
        self.assertEqual(features["G_max"], 60.0)
        self.assertEqual(features["R_min"], 30.0)
        self.assertEqual(features["R_max"], 80.0)


if __name__ == "__main__":
    unittest.main()
