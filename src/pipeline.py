"""Baselines (Week 10). Pipelines A, B, C follow in Week 12 (settings in configs/).

Data types between stages:
  gray            : uint8 (H, W), 0-255
  binary, opened  : uint8 (H, W), {0, 255}
  box             : (x1, y1, x2, y2) ints at working width, or None
"""
import time

import cv2
import numpy as np

from src import morphology as mo
from src import segmentation as seg


def _baseline(gray, cfg, return_stages):
    st = {"gray": gray}
    if cfg["baseline"] == "trivial":  # fixed threshold 127 on the raw image
        st["binary"] = seg.threshold_binary(gray, 127)
        box = mo.largest_box(st["binary"])
    else:  # simple: Otsu + one 3x3 opening
        t = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
        st["binary"] = seg.threshold_binary(gray, t)
        st["opened"] = cv2.morphologyEx(st["binary"], cv2.MORPH_OPEN,
                                        np.ones((3, 3), np.uint8))
        box = mo.largest_box(st["opened"])
    return (box, st) if return_stages else box


def run_config(gray, cfg, return_stages=False):
    """gray uint8 -> box (x1, y1, x2, y2) or None; with return_stages also a
    dict of stage images. Only the two baselines exist so far."""
    if cfg.get("baseline"):
        return _baseline(gray, cfg, return_stages)
    raise NotImplementedError("Pipelines A, B, C are added in Week 12")


def timed_run(gray, cfg):
    """Return (box, seconds)."""
    t0 = time.perf_counter()
    box = run_config(gray, cfg)
    return box, time.perf_counter() - t0
