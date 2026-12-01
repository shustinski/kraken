from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from contour.utils import _imread_unicode_safe, ensure_binary_mask, scan_image_files


class UtilsTests(unittest.TestCase):
    def test_binary_mask_normalization_avoids_unique_on_large_masks(self) -> None:
        mask = np.tile(np.array([0, 255], dtype=np.uint8), (2000, 1000))
        with patch("contour.utils.np.unique", side_effect=AssertionError("expensive unique")):
            result = ensure_binary_mask(mask)
        np.testing.assert_array_equal(result, mask)

    def test_binary_mask_normalization_preserves_two_level_and_otsu_behavior(self) -> None:
        two_levels = np.array([[20, 70], [70, 20]], dtype=np.uint8)
        np.testing.assert_array_equal(ensure_binary_mask(two_levels), np.full((2, 2), 255, dtype=np.uint8))
        multilevel = np.array([[0, 20, 120, 255]], dtype=np.uint8)
        _, expected = cv2.threshold(multilevel, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        np.testing.assert_array_equal(ensure_binary_mask(multilevel), expected)

    def test_imread_unicode_safe_skips_cv2_imread_for_non_ascii_paths(self) -> None:
        image_path = Path("D:/OZI/Нейронка/jpg/sample.jpg")
        decoded = np.zeros((2, 2), dtype=np.uint8)

        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("contour.utils.cv2.imread") as cv2_imread,
            patch(
                "contour.utils.np.fromfile",
                return_value=np.array([1, 2, 3], dtype=np.uint8),
            ) as np_fromfile,
            patch("contour.utils.cv2.imdecode", return_value=decoded) as cv2_imdecode,
        ):
            result = _imread_unicode_safe(image_path, 1)

        self.assertIs(result, decoded)
        cv2_imread.assert_not_called()
        np_fromfile.assert_called_once_with(str(image_path), dtype=np.uint8)
        cv2_imdecode.assert_called_once()

    def test_imread_unicode_safe_raises_before_cv2_imread_for_missing_file(self) -> None:
        missing_path = Path("missing-image.jpg")

        with patch("contour.utils.cv2.imread") as cv2_imread:
            with self.assertRaises(FileNotFoundError):
                _imread_unicode_safe(missing_path, 1)

        cv2_imread.assert_not_called()

    def test_scan_image_files_skips_underscore_prefixed_images(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            keep = root / "frame_001.png"
            hidden = root / "_frame_002.png"
            not_image = root / "notes.txt"
            keep.write_bytes(b"")
            hidden.write_bytes(b"")
            not_image.write_text("ignore", encoding="utf-8")

            self.assertEqual(scan_image_files(root), [str(keep)])


if __name__ == "__main__":
    unittest.main()
