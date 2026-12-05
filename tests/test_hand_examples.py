"""Hand-worked examples (spec 3.4): every NumPy implementation is run on a small patch
whose answer was worked out on paper in report/notes/hand_examples.md. The numbers in
these asserts are the hand-computed ones."""
import numpy as np

from src import data


# ------------------------------------------------------------------ M1
def test_m1_gray_conversion_2x2():
    rgb = np.array([[[200, 100, 50], [0, 0, 255]],
                    [[255, 255, 255], [10, 20, 30]]], np.uint8)
    # 0.299 R + 0.587 G + 0.114 B: 124.2 -> 124, 29.07 -> 29, 255 -> 255, 18.15 -> 18
    assert data.rgb_to_gray(rgb).tolist() == [[124, 29], [255, 18]]


def test_m1_downsample_and_quantize_4x4():
    img = np.array([[10, 50, 90, 130], [20, 60, 100, 140],
                    [30, 70, 110, 150], [40, 80, 120, 160]], np.uint8)
    assert data.downsample(img, 2).tolist() == [[10, 90], [30, 110]]
    # L = 4 levels -> step 256 / 4 = 64: value // 64 * 64
    assert data.quantize(img, 4)[0].tolist() == [0, 0, 64, 128]
    assert data.quantize(data.downsample(img, 2), 4).tolist() == [[0, 64], [0, 64]]
