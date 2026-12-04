"""Shared synthetic test image: a car-like gray scene with a striped 'plate'."""
import numpy as np
import pytest


def make_scene(w=640, h=480, plate=(250, 300, 390, 345), seed=0):
    """Gray scene; plate = bright rectangle with dark vertical character strokes."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 90.0) + rng.normal(0, 3, (h, w))
    img[200:400, 100:540] = 60 + rng.normal(0, 3, (200, 440))  # car body
    x1, y1, x2, y2 = plate
    img[y1:y2, x1:x2] = 225
    for x in range(x1 + 6, x2 - 6, 11):  # character strokes
        img[y1 + 7:y2 - 7, x:x + 4] = 25
    return np.clip(img, 0, 255).astype(np.uint8), plate


@pytest.fixture
def scene():
    return make_scene()
