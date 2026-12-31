from unittest.mock import patch

import cv2
import numpy as np
import pytest
from PIL import Image

from mokuro.utils import InvalidImage, imread


@pytest.mark.parametrize("mode", ["L", "RGB", "CMYK"])
def test_jpeg_keeps_bgr_pixels_and_ignores_exif_rotation(tmp_path, mode):
    path = tmp_path / "ページ.jpg"
    image = Image.fromarray(np.random.default_rng(42).integers(256, size=(31, 57, 3), dtype=np.uint8))
    exif = Image.Exif()
    exif[274] = 6
    image.convert(mode).save(path, exif=exif)
    with Image.open(path) as original:
        expected = np.asarray(original.convert("RGB"))[:, :, ::-1]
    with patch("cv2.imdecode", wraps=cv2.imdecode) as decode:
        np.testing.assert_array_equal(imread(path), expected)
    assert decode.called == (mode != "CMYK")


@pytest.mark.parametrize("error", [None, cv2.error("unsupported JPEG")])
def test_jpeg_uses_pillow_if_opencv_cannot_decode(tmp_path, error):
    path = tmp_path / "page.jpg"
    Image.new("L", (11, 17), 73).save(path)
    with patch("cv2.imdecode", return_value=None, side_effect=error):
        np.testing.assert_array_equal(imread(path), np.full((17, 11, 3), 73, np.uint8))


def test_truncated_jpeg_still_fails(tmp_path):
    path = tmp_path / "incomplete.jpg"
    Image.new("RGB", (100, 100)).save(path)
    path.write_bytes(path.read_bytes()[:-2])
    with patch("cv2.imdecode") as decode, pytest.raises(InvalidImage):
        imread(path)
    decode.assert_not_called()
