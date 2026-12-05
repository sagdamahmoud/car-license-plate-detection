import cv2
import numpy as np
from skimage.filters import threshold_otsu

from src import segmentation as s

IMG = np.random.default_rng(0).integers(0, 256, (50, 60), dtype=np.uint8)


def test_otsu_matches_opencv_and_skimage():
    t_cv = cv2.threshold(IMG, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    assert s.otsu_threshold(IMG) == int(t_cv)
    assert s.otsu_threshold(IMG) == int(threshold_otsu(IMG))


def test_otsu_two_modes():
    img = np.r_[np.full(500, 40), np.full(500, 200)].astype(np.uint8)
    assert 40 <= s.otsu_threshold(img) < 200
