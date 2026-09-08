import unittest

import numpy as np

from dataset_vggt.hypersim_dataset import rectify_skewed_intrinsics


class HypersimRectificationTest(unittest.TestCase):
    def test_zero_skew_is_identity(self):
        rng = np.random.default_rng(7)
        image = rng.integers(0, 256, size=(32, 40, 3), dtype=np.uint8)
        depth = rng.uniform(0.1, 10.0, size=(32, 40)).astype(np.float32)
        intrinsic = np.array([[50.0, 0.0, 19.0], [0.0, 52.0, 15.0], [0.0, 0.0, 1.0]], np.float32)

        out_image, out_depth, out_k, valid = rectify_skewed_intrinsics(image, depth, intrinsic)

        self.assertTrue(np.array_equal(out_image, image))
        self.assertTrue(np.array_equal(out_depth, depth))
        self.assertTrue(np.array_equal(out_k, intrinsic))
        self.assertTrue(valid.all())

    def test_rectification_preserves_rays_and_depth_boundaries(self):
        height, width = 48, 64
        image = np.full((height, width, 3), 127, dtype=np.uint8)
        depth = np.ones((height, width), dtype=np.float32)
        depth[:, width // 2 :] = 7.0
        intrinsic = np.array(
            [[70.0, 12.0, 31.0], [0.0, 72.0, 23.0], [0.0, 0.0, 1.0]], np.float32
        )

        out_image, out_depth, out_k, valid = rectify_skewed_intrinsics(image, depth, intrinsic)

        self.assertEqual(float(out_k[0, 1]), 0.0)
        self.assertEqual(float(out_k[1, 0]), 0.0)
        self.assertGreater(int((~valid).sum()), 0)
        self.assertTrue(np.all(out_depth[~valid] == 0))
        self.assertTrue(np.all(out_image[~valid] == 0))
        self.assertTrue(set(np.unique(out_depth)).issubset({0.0, 1.0, 7.0}))

        rect_pixels = np.array(
            [[4.0, 12.0, 40.0, 58.0], [3.0, 36.0, 20.0, 44.0], [1.0, 1.0, 1.0, 1.0]],
            dtype=np.float64,
        )
        source_pixels = intrinsic.astype(np.float64) @ np.linalg.inv(out_k) @ rect_pixels
        source_pixels /= source_pixels[2:3]
        source_rays = np.linalg.inv(intrinsic.astype(np.float64)) @ source_pixels
        rectified_rays = np.linalg.inv(out_k.astype(np.float64)) @ rect_pixels
        self.assertLess(float(np.max(np.abs(source_rays - rectified_rays))), 1e-6)


if __name__ == "__main__":
    unittest.main()
