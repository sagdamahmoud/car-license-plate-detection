import numpy as np
from skimage.metrics import peak_signal_noise_ratio

from src import metrics


def test_metrics_by_hand():
    a = np.array([[0, 0], [0, 0]], np.uint8)
    b = np.array([[0, 0], [0, 10]], np.uint8)
    assert metrics.mse(a, b) == 25.0
    assert abs(metrics.psnr(a, b) - 10 * np.log10(255 ** 2 / 25)) < 1e-12
    assert metrics.box_iou((0, 0, 4, 4), (2, 2, 6, 6)) == 4 / 28
    assert metrics.image_iou(None, [(0, 0, 1, 1)]) == 0.0
    assert metrics.psnr(a, a) == float("inf")


def test_psnr_matches_skimage():
    img = np.random.default_rng(0).integers(0, 256, (60, 80), dtype=np.uint8)
    assert abs(metrics.psnr(img, img[::-1])
               - peak_signal_noise_ratio(img, img[::-1])) < 1e-9


def test_two_plates_best_match_and_mask_iou():
    gts = [(0, 0, 10, 10), (50, 50, 60, 60)]
    assert metrics.image_iou((50, 50, 60, 60), gts) == 1.0
    m = np.array([[1, 1], [0, 0]])
    n = np.array([[1, 0], [0, 0]])
    assert metrics.mask_iou(m, n) == 0.5
