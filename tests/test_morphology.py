import cv2
import numpy as np
from scipy import ndimage

from src import morphology as m

RNG = np.random.default_rng(0)
B = RNG.random((40, 50)) > 0.6


def test_erode_dilate_match_opencv():
    for shape, w, h in (("rect", 3, 3), ("rect", 7, 3), ("ellipse", 5, 5)):
        se = m.structuring_element(shape, w, h)
        u = se.astype(np.uint8)
        b8 = B.astype(np.uint8) * 255
        assert np.array_equal(m.erode(B, se), cv2.erode(b8, u) > 0)
        assert np.array_equal(m.dilate(B, se), cv2.dilate(b8, u) > 0)


def test_open_close_match_opencv():
    se = np.ones((3, 5), bool)
    b8 = B.astype(np.uint8) * 255
    assert np.array_equal(m.opening(B, se),
                          cv2.morphologyEx(b8, cv2.MORPH_OPEN, se.astype(np.uint8)) > 0)
    assert np.array_equal(m.closing(B, se),
                          cv2.morphologyEx(b8, cv2.MORPH_CLOSE, se.astype(np.uint8)) > 0)


def test_fill_holes_matches_scipy():
    rng = np.random.default_rng(1)
    for _ in range(3):
        b = rng.random((30, 30)) > 0.5
        assert np.array_equal(m.fill_holes(b), ndimage.binary_fill_holes(b))


def test_labelling_matches_opencv():
    n, lab = m.label_components(B)
    n_cv, _, stats, _ = cv2.connectedComponentsWithStats(B.astype(np.uint8), connectivity=8)
    assert n == n_cv
    mine = sorted(np.bincount(lab.ravel())[1:])
    assert mine == sorted(stats[1:, cv2.CC_STAT_AREA])


def test_erosion_by_hand_5x5():
    b = np.zeros((5, 5), bool)
    b[1:4, 1:4] = True
    out = m.erode(b, np.ones((3, 3), bool))
    assert out.sum() == 1 and out[2, 2]


def test_closing_joins_strokes_and_select_plate():
    b = np.zeros((100, 200), np.uint8)
    for x in range(60, 120, 8):
        b[40:60, x:x + 3] = 255
    se = np.ones((3, 17), np.uint8)
    closed = cv2.morphologyEx(b, cv2.MORPH_CLOSE, se)
    assert len(m.components(closed)) == 1
    cfg = dict(min_area_frac=0.002, max_area_frac=0.1, aspect_min=2, aspect_max=6.5,
               min_extent=0.45)
    assert m.select_plate(closed, closed, cfg) is not None
    assert m.remove_small_objects(b, 1000).sum() == 0
