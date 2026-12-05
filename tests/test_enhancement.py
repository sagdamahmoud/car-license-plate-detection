import cv2
import numpy as np

from src import enhancement as e

RNG = np.random.default_rng(0)
IMG = RNG.integers(0, 256, (50, 60), dtype=np.uint8)


def test_conv2d_matches_filter2d():
    k = RNG.random((5, 3))
    ref = cv2.filter2D(IMG.astype(np.float64), -1, k, borderType=cv2.BORDER_REFLECT_101)
    assert np.abs(e.conv2d(IMG, k) - ref).max() < 1e-9


def test_hist_equalize_matches_opencv():
    diff = np.abs(e.hist_equalize(IMG).astype(int) - cv2.equalizeHist(IMG).astype(int))
    assert diff.max() <= 1


def test_gaussian_kernel_matches_opencv():
    k1 = cv2.getGaussianKernel(5, 1.2)
    assert np.abs(e.gaussian_kernel(5, 1.2) - k1 @ k1.T).max() < 1e-9


def test_point_ops_ranges():
    assert e.negative(np.array([[0, 255]], np.uint8)).tolist() == [[255, 0]]
    assert e.gamma_transform(IMG, 0.5).mean() > IMG.mean()
    assert e.log_transform(IMG).dtype == np.uint8
    s = e.contrast_stretch(IMG // 4 + 60)
    assert s.min() == 0 and s.max() == 255


def test_sharpen_dtype():
    assert e.laplacian_sharpen(IMG).dtype == np.uint8
    assert e.gradient_sharpen(IMG).dtype == np.uint8


def test_gaussian_smooth_matches_opencv_default_sigma():
    """sigma = 0: OpenCV's fixed small kernels (5x5 = [1, 4, 6, 4, 1] / 16)."""
    for k in (3, 5, 7):
        diff = np.abs(e.gaussian_smooth(IMG, k).astype(int)
                      - cv2.GaussianBlur(IMG, (k, k), 0).astype(int))
        assert diff.max() <= 1
    assert np.allclose(e.gaussian_kernel(5)[2], np.array([1, 4, 6, 4, 1]) * 6 / 256)
