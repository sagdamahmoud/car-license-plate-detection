import cv2
import numpy as np
from skimage.filters import threshold_otsu

from src import segmentation as s

IMG = np.random.default_rng(0).integers(0, 256, (50, 60), dtype=np.uint8)
P = np.array([[10, 10, 10, 200, 200], [10, 10, 10, 200, 200], [10, 10, 10, 200, 200],
              [10, 10, 200, 200, 200], [10, 10, 200, 200, 200]], float)


def test_sobel_matches_opencv():
    for dx, dy, fn in ((1, 0, s.sobel_x), (0, 1, s.sobel_y)):
        ref = cv2.Sobel(IMG, cv2.CV_64F, dx, dy, ksize=3)
        assert np.abs(fn(IMG) - ref).max() < 1e-9


def test_sobel_by_hand_patch():
    valid = [[(P[i:i + 3, j:j + 3] * s.SOBEL_X).sum() for j in range(3)]
             for i in range(3)]
    assert valid == [[0, 760, 760], [190, 760, 570], [570, 760, 190]]


def test_otsu_matches_opencv_and_skimage():
    t_cv = cv2.threshold(IMG, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    assert s.otsu_threshold(IMG) == int(t_cv)
    assert s.otsu_threshold(IMG) == int(threshold_otsu(IMG))


def test_otsu_two_modes():
    img = np.r_[np.full(500, 40), np.full(500, 200)].astype(np.uint8)
    assert 40 <= s.otsu_threshold(img) < 200


def test_other_detectors_shapes():
    for fn in (s.prewitt_mag, s.roberts_mag, s.laplacian, s.log_response):
        assert fn(IMG).shape == IMG.shape
    assert abs(s.log_kernel(9, 1.4).sum()) < 1e-9


def test_link_rows_fills_small_gaps_only():
    b = np.zeros((1, 20), np.uint8)
    b[0, [2, 5, 15]] = 255
    out = s.link_rows(b, 3)
    assert out[0, 2:6].all() and not out[0, 6:15].any()


def test_otsu_constant_image_like_opencv():
    for v in (0, 100, 255):
        img = np.full((4, 9), v, np.uint8)
        assert s.otsu_threshold(img) == int(cv2.threshold(img, 0, 255, cv2.THRESH_OTSU)[0])


def test_hough_removes_long_lines_only():
    """A 60-px vertical line is found and erased; 10-px strokes survive."""
    b = np.zeros((80, 80), np.uint8)
    b[10:70, 5] = 255                      # long line (pole)
    for x in range(30, 70, 8):
        b[35:45, x] = 255                  # short strokes (characters)
    segs = s.hough_lines(b, min_len=40, max_gap=3, threshold=20)
    assert segs and all(abs(x1 - 5) <= 1 and abs(x2 - 5) <= 1 for x1, _, x2, _ in segs)
    out = s.remove_long_lines(b, 40)
    assert out[10:70, 5].sum() == 0 and out[35:45, 30:70].sum() == b[35:45, 30:70].sum()
