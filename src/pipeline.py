"""Baselines and the configurable Pipelines A, B, C (settings live in configs/).

Every stage reads its parameters from the config dict, so a study changes one key
and nothing else. Library calls (OpenCV / SciPy) are used inside the pipeline for
speed; each one has a NumPy twin in src/ that is tested to give the same result
(tests/, scripts/verify_numpy.py and notebooks/03_stage_studies.ipynb).

Data types between stages (see report/figures/block_*.png):
  gray, enhanced, smooth, edges : uint8 (H, W), 0-255
  binary, closed, opened         : uint8 (H, W), {0, 255}
  box                            : (x1, y1, x2, y2) ints at working width, or None
"""
import time

import cv2
import numpy as np
from scipy import ndimage

from src import enhancement as enh
from src import frequency as freq
from src import morphology as mo
from src import segmentation as seg


def _prefilter(gray, cfg):
    """Optional restoration before everything else (ablation A2, noisy inputs)."""
    m, k = cfg.get("prefilter", "none"), cfg.get("prefilter_size", 3)
    if m == "median":
        return cv2.medianBlur(gray, k)  # = restoration.median_filter
    if m == "mean":
        return cv2.blur(gray, (k, k))  # = restoration.arithmetic_mean
    if m != "none":
        raise ValueError(m)
    return gray


def _remove_long_lines(binary, cfg):
    """Ablation A7: Hough line removal, lines longer than remove_lines x image height."""
    frac = cfg.get("remove_lines", 0)
    return seg.remove_long_lines(binary, int(frac * binary.shape[0])) if frac else binary


def _enhance(gray, cfg):
    """Point operation or grayscale morphology chosen by cfg['enhance']."""
    m = cfg.get("enhance", "none")
    if m == "equalize":
        return cv2.equalizeHist(gray)  # = enh.hist_equalize (max diff 1)
    if m == "gamma":
        return enh.gamma_transform(gray, cfg.get("gamma", 0.7))
    if m == "stretch":
        return enh.contrast_stretch(gray)
    if m == "log":
        return enh.log_transform(gray)
    if m == "negative":
        return enh.negative(gray)
    if m == "laplacian_sharpen":  # g = f - c * Laplacian(f)
        return enh.laplacian_sharpen(gray, cfg.get("sharpen_c", 1.0))
    if m == "gradient_sharpen":  # g = f + alpha * |grad f|
        return enh.gradient_sharpen(gray, cfg.get("sharpen_alpha", 0.5))
    if m == "blackhat":  # dark characters on a light plate stand out
        se = cv2.getStructuringElement(cv2.MORPH_RECT, tuple(cfg.get("bh_se", [15, 5])))
        return cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, se)
    if m != "none":
        raise ValueError(m)
    return gray


def _smooth(gray, cfg):
    """Spatial or frequency-domain smoothing chosen by cfg['smooth']."""
    m, k = cfg.get("smooth", "none"), cfg.get("ksize", 5)
    if m == "gaussian":
        return cv2.GaussianBlur(gray, (k, k), 0)  # = enh.gaussian_smooth
    if m == "median":
        return cv2.medianBlur(gray, k)  # = restoration.median_filter
    if m == "mean":
        return cv2.blur(gray, (k, k))  # = enh.mean_smooth
    if m == "frequency":
        return freq.lowpass_u8(gray, cfg.get("freq_kind", "gaussian"),
                               cfg.get("d0_frac", 0.10), cfg.get("freq_order", 2))
    if m != "none":
        raise ValueError(m)
    return gray


def _edge_response(gray, cfg):
    """Raw float64 edge response chosen by cfg['edge']."""
    m = cfg.get("edge", "sobel_x")
    if m == "sobel_x":
        return np.abs(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3))  # = seg.sobel_x
    if m == "sobel_mag":
        return np.hypot(cv2.Sobel(gray, cv2.CV_64F, 1, 0), cv2.Sobel(gray, cv2.CV_64F, 0, 1))
    if m == "prewitt":
        return seg.prewitt_mag(gray)
    if m == "roberts":
        return seg.roberts_mag(gray)
    if m == "laplacian":
        return np.abs(seg.laplacian(gray))
    if m == "log":
        return np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), cfg.get("log_sigma", 1.4)),
                                    cv2.CV_64F))
    raise ValueError(m)


def _edges(gray, cfg):
    """Edge response scaled to uint8.

    edge_norm 'max' divides by the strongest edge; 'p99.5' divides by the 99.5th
    percentile and clips, so one very strong edge does not darken every other edge.
    """
    r = _edge_response(gray, cfg)
    if cfg.get("edge_norm", "max") == "max":
        return seg.to_uint8(r)
    ref = max(np.percentile(r, cfg.get("edge_pct", 99.5)), 1e-9)
    return np.uint8(np.clip(np.round(255 * r / ref), 0, 255))


def _threshold_value(edges, cfg):
    """Threshold t (pixels > t are edges) for 'fixed' or 'otsu'."""
    if cfg.get("threshold", "otsu") == "fixed":
        return cfg.get("t", 127)
    return cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]


def _binaries(edges, cfg):
    """One binary per threshold level. 'adaptive' gives a single local threshold."""
    if cfg.get("threshold", "otsu") == "adaptive":
        return [seg.adaptive_threshold(edges, cfg.get("adaptive", "gaussian"),
                                       cfg.get("block", 31), cfg.get("c", -5))]
    t = _threshold_value(edges, cfg)
    return [seg.threshold_binary(edges, min(t * m, 254))
            for m in cfg.get("thresh_mult", [1])]


def _clean(binary, cfg, close_wh):
    """Closing (w x h) + opening + hole filling + small-object removal, in cfg order."""
    out = _remove_long_lines(binary, cfg)
    if cfg.get("link_gap", 0) > 0:
        out = seg.link_rows(out, cfg["link_gap"])
    ops = []
    if close_wh is not None:
        se_c = mo.structuring_element(cfg.get("se_shape", "rect"), *close_wh)
        ops.append(("close", se_c.astype(np.uint8)))
    o = cfg.get("open_size", 0)
    if o > 0:
        ops.append(("open", np.ones((o, o), np.uint8)))
    if cfg.get("order", "close_open") == "open_close":
        ops.reverse()
    code = {"close": cv2.MORPH_CLOSE, "open": cv2.MORPH_OPEN}
    for name, se in ops:
        out = cv2.morphologyEx(out, code[name], se)
    if cfg.get("fill_holes", False):  # = mo.fill_holes (tested equal)
        out = np.where(ndimage.binary_fill_holes(out > 0), 255, 0).astype(np.uint8)
    if cfg.get("min_area", 0) > 0:
        out = mo.remove_small_objects(out, cfg["min_area"])
    return out


def _closings(cfg):
    """List of closing SE sizes (w, h). 'closings' (multi-scale) wins over close_w."""
    if "closings" in cfg:
        return [None if c is None else tuple(c) for c in cfg["closings"]]
    if cfg.get("close_w", 0) > 0:
        return [(cfg["close_w"], cfg.get("close_h", 3))]
    return [None]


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
    """gray uint8 -> box (x1, y1, x2, y2) or None; with return_stages also a dict
    of stage images, the candidate boxes and the time of each stage in ms."""
    if cfg.get("baseline"):
        return _baseline(gray, cfg, return_stages)
    st, times = {"gray": gray}, {}

    def timed(name, fn, *args):
        t0 = time.perf_counter()
        out = fn(*args)
        times[name] = times.get(name, 0.0) + 1000 * (time.perf_counter() - t0)
        return out

    st["restored"] = timed("restore", _prefilter, gray, cfg)
    st["enhanced"] = timed("enhance", _enhance, st["restored"], cfg)
    st["smooth"] = timed("smooth", _smooth, st["enhanced"], cfg)
    st["edges"] = timed("edges", _edges, st["smooth"], cfg)
    binaries = timed("threshold", _binaries, st["edges"], cfg)
    st["binary"] = binaries[0]
    masks = [timed("morphology", _clean, b, cfg, wh)
             for b in binaries for wh in _closings(cfg)]
    st["opened"] = np.maximum.reduce(masks)  # union, for display only
    if cfg.get("select", "largest") == "rules":
        box, cands = timed("select", mo.select_plate_multi, masks, gray,
                           st["edges"], cfg)
        st["candidates"] = cands
    else:
        box = timed("select", mo.largest_box, masks[0])
    st["times_ms"] = times
    return (box, st) if return_stages else box


def timed_run(gray, cfg):
    """Return (box, seconds)."""
    t0 = time.perf_counter()
    box = run_config(gray, cfg)
    return box, time.perf_counter() - t0
