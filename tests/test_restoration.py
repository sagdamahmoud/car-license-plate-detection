import cv2
import numpy as np

from src import data
from src import restoration as r
from src.metrics import psnr

IMG = np.random.default_rng(0).integers(0, 256, (40, 50), dtype=np.uint8)


def test_median_matches_opencv():
    for k in (3, 5):
        assert np.array_equal(r.median_filter(IMG, k), cv2.medianBlur(IMG, k))


def test_all_filters_run_and_keep_dtype():
    for f in r.FILTERS.values():
        out = f(IMG)
        assert out.shape == IMG.shape and out.dtype == np.uint8


def test_median_beats_mean_on_salt_pepper():
    clean = cv2.GaussianBlur(IMG, (9, 9), 0)
    noisy = data.degrade(clean, "salt_pepper", 0.1, 0)
    assert psnr(clean, r.median_filter(noisy)) > psnr(clean, r.arithmetic_mean(noisy))


def test_contraharmonic_sign_of_q():
    img = np.full((9, 9), 100, np.uint8)
    img[4, 4] = 0  # pepper
    assert r.contraharmonic_mean(img, 3, 1.5)[4, 4] > r.contraharmonic_mean(img, 3, -1.5)[4, 4]


def test_arithmetic_by_hand():
    img = np.array([[10, 10, 10], [10, 100, 10], [10, 10, 10]], np.uint8)
    assert r.arithmetic_mean(img, 3)[1, 1] == 20  # (8*10 + 100) / 9 = 20
