import cv2
import numpy as np

from src import morphology as m

RNG = np.random.default_rng(0)
B = RNG.random((40, 50)) > 0.6


def test_labelling_matches_opencv():
    n, lab = m.label_components(B)
    n_cv, _, stats, _ = cv2.connectedComponentsWithStats(B.astype(np.uint8), connectivity=8)
    assert n == n_cv
    mine = sorted(np.bincount(lab.ravel())[1:])
    assert mine == sorted(stats[1:, cv2.CC_STAT_AREA])
