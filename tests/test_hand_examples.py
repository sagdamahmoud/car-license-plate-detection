"""Hand-worked examples (spec 3.4): every NumPy implementation is run on a small patch
whose answer was worked out on paper in report/notes/hand_examples.md. The numbers in
these asserts are the hand-computed ones."""
import cv2
import numpy as np

from src import data
from src import enhancement as enh
from src import morphology as mo
from src import restoration as rest
from src import segmentation as seg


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


# ------------------------------------------------------------------ M2
P5 = np.full((5, 5), 10, np.uint8)
P5[2, 2] = 100


def test_m2_mean_3x3_on_5x5_patch():
    k = enh.mean_kernel(3)
    # valid output size = (N - F + 2P) / S + 1 = (5 - 3 + 0) / 1 + 1 = 3
    valid = [[(P5[i:i + 3, j:j + 3] * k).sum() for j in range(3)] for i in range(3)]
    assert np.allclose(valid, 20.0)  # every window holds the 100: (8*10 + 100) / 9
    same = enh.conv2d(P5, k)  # 'same' size with reflect padding
    assert same.shape == (5, 5) and np.isclose(same[0, 0], 10) and np.isclose(same[2, 2], 20)


def test_m2_hist_equalization_3x3():
    img = np.array([[50, 50, 100], [100, 100, 150], [150, 200, 200]], np.uint8)
    # cdf: 50 -> 2, 100 -> 5, 150 -> 7, 200 -> 9; s = round((cdf - 2) * 255 / 7)
    out = enh.hist_equalize(img)
    assert out.tolist() == [[0, 0, 109], [109, 109, 182], [182, 255, 255]]
    assert np.abs(out.astype(int) - cv2.equalizeHist(img)).max() <= 1


def test_m2_median_vs_mean_with_salt():
    p = np.array([[10, 20, 30], [40, 255, 60], [70, 80, 90]], np.uint8)
    # sorted: 10 20 30 40 60 70 80 90 255 -> median 60; mean 655 / 9 = 72.8 -> 73
    assert rest.median_filter(p, 3)[1, 1] == 60
    assert rest.arithmetic_mean(p, 3)[1, 1] == 73


# ------------------------------------------------------------------ M3
def test_m3_sobel_x_5x5():
    p = np.array([[10, 10, 10, 200, 200]] * 3 + [[10, 10, 200, 200, 200]] * 2, float)
    valid = [[(p[i:i + 3, j:j + 3] * seg.SOBEL_X).sum() for j in range(3)]
             for i in range(3)]
    assert valid == [[0, 760, 760], [190, 760, 570], [570, 760, 190]]
    assert np.array_equal(seg.sobel_x(p)[1:4, 1:4], valid)


def test_m3_otsu_three_gray_levels():
    img = np.array([[20, 20, 20], [20, 60, 60], [200, 200, 200]], np.uint8)
    # t = 20: w0 = 4/9, mu0 = 20, mu1 = 144    -> sigma_b^2 = 20/81 * 124^2 = 3796.5
    # t = 60: w0 = 6/9, mu0 = 33.3, mu1 = 200  -> sigma_b^2 = 18/81 * 166.7^2 = 6172.8
    assert seg.otsu_threshold(img) == 60
    assert seg.otsu_threshold(img) == int(cv2.threshold(img, 0, 255, cv2.THRESH_OTSU)[0])


def test_m3_dft_2x2_and_filter_values():
    from src import frequency as fr
    f = np.array([[1.0, 2.0], [3.0, 4.0]])
    # F(u,v) = sum f(x,y) e^{-j2pi(ux/2 + vy/2)}: F00 = 10, F01 = -2, F10 = -4, F11 = 0
    assert np.allclose(np.fft.fft2(f), [[10, -2], [-4, 0]])
    assert np.allclose(np.real(np.fft.ifft2(np.fft.fft2(f))), f)
    shape = (16, 16)  # centre (8, 8); the point (8, 12) is at distance D = 4 = D0
    assert fr.ideal_lowpass(shape, 4)[8, 12] == 1.0
    assert np.isclose(fr.butterworth_lowpass(shape, 4, 2)[8, 12], 0.5)
    assert np.isclose(fr.gaussian_lowpass(shape, 4)[8, 12], np.exp(-0.5))  # 0.607


# ------------------------------------------------------------------ M4
SQUARE = np.zeros((5, 5), bool)
SQUARE[1:4, 1:4] = True


def test_m4_erode_dilate_5x5():
    se = np.ones((3, 3), bool)
    assert mo.erode(SQUARE, se).sum() == 1 and mo.erode(SQUARE, se)[2, 2]
    assert mo.dilate(SQUARE, se).all()  # the 3x3 block grows to the full 5x5


def test_m4_closing_joins_strokes_opening_removes_them():
    row = np.array([[1, 0, 1, 0, 1]], bool)
    se = np.ones((1, 3), bool)
    assert mo.closing(row, se).tolist() == [[True] * 5]
    assert mo.opening(row, se).tolist() == [[False] * 5]


def test_m4_hole_filling_ring():
    ring = SQUARE.copy()
    ring[2, 2] = False
    assert mo.fill_holes(ring).sum() == 9 and mo.fill_holes(ring)[2, 2]


def test_m4_labelling_8_vs_4_connectivity():
    b = np.array([[1, 1, 0, 0, 0], [1, 1, 0, 0, 0], [0, 0, 1, 0, 0],
                  [0, 0, 0, 1, 1], [0, 0, 0, 1, 1]], np.uint8)
    n, lab = mo.label_components(b)  # 8-connected: diagonals join -> 1 object
    assert n == 2 and np.bincount(lab.ravel())[1] == 9
    n4, _ = cv2.connectedComponents(b, connectivity=4)  # 4-connected: 3 objects
    assert n4 == 4


def test_m4_char_transitions():
    crop = np.tile(np.array([255, 0] * 4 + [255], np.uint8), (4, 1))  # 4 x 9 stripes
    # middle rows 1 and 2; each row changes 8 times
    assert mo.char_transitions(crop) == 8.0
    assert mo.char_transitions(np.full((4, 9), 100, np.uint8)) == 0.0


def test_m4_otsu_separability():
    two = np.array([[0, 0, 200, 200]] * 2, np.uint8)  # two levels -> eta = 1
    assert np.isclose(mo.otsu_separability(two), 1.0)
    ramp = np.arange(256, dtype=np.uint8).reshape(16, 16)  # uniform -> eta = 0.75
    assert abs(mo.otsu_separability(ramp) - 0.75) < 0.01


def test_m4_boundary_extraction():
    # 3x3 block: erosion leaves the centre, so the boundary is the 8-pixel ring
    b = mo.boundary(SQUARE)
    assert b.sum() == 8 and not b[2, 2] and b[1, 1]
