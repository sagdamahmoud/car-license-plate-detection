"""Check every team-written NumPy implementation against OpenCV / scikit-image / SciPy
on real dev images (not only random arrays). Writes experiments/w12_numpy_vs_library.csv.

Usage: python -m scripts.verify_numpy
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.filters import threshold_otsu

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data, metrics  # noqa: E402
from src import enhancement as enh  # noqa: E402
from src import frequency as freq  # noqa: E402
from src import morphology as mo  # noqa: E402
from src import restoration as rest  # noqa: E402
from src import segmentation as seg  # noqa: E402
from src.evaluate import DATA, ROOT, SPLITS  # noqa: E402
from src.pipeline import run_config  # noqa: E402

N_IMAGES = 5


def gaussian_freq_vs_spatial(gray, d0_frac=0.10):
    """Frequency Gaussian low-pass vs cv2.GaussianBlur with the matching sigma.

    On the zero-padded P x Q grid, H = exp(-D^2 / (2 D0^2)) with D in frequency
    samples. Its spatial kernel is a Gaussian with sigma = P / (2 pi D0) rows and
    Q / (2 pi D0) columns: the padded grid is not square, so the two sigmas differ.
    """
    h, w = gray.shape
    d0 = d0_frac * 2 * w
    out_f = freq.apply_filter(gray.astype(np.float64), "gaussian", d0)
    sx, sy = 2 * w / (2 * np.pi * d0), 2 * h / (2 * np.pi * d0)
    out_s = cv2.GaussianBlur(gray.astype(np.float64), (0, 0), sigmaX=sx, sigmaY=sy,
                             borderType=cv2.BORDER_CONSTANT)  # zero padding, like the DFT
    m = int(np.ceil(4 * max(sx, sy)))
    inner = (slice(m, h - m), slice(m, w - m))
    return out_f, out_s, inner, (sx, sy)


def main():
    """Compare on N_IMAGES dev images; print and save one row per implementation."""
    img_dir, _ = data.find_dataset(DATA)
    names = data.read_split(SPLITS, "dev")[:N_IMAGES]
    import yaml
    ref_cfg = yaml.safe_load((ROOT / "configs" / "pipeline_c.yaml").read_text())
    rows = {}

    def add(owner, ours, lib, border, diff, exact_needed=True, note=""):
        key = (owner, ours, lib)
        r = rows.setdefault(key, dict(owner=owner, numpy_function=ours, library=lib,
                                      border=border, max_abs_diff=0.0, note=note,
                                      tolerance="identical" if exact_needed else note))
        r["max_abs_diff"] = max(r["max_abs_diff"], float(diff))

    for name in names:
        gray, rgb, _ = data.load_image(data.image_path(img_dir, name), 400)
        f = gray.astype(np.float64)
        # ---- M1
        add("M1", "data.rgb_to_gray", "cv2.cvtColor(RGB2GRAY)", "-",
            np.abs(data.rgb_to_gray(rgb).astype(int) - cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                   .astype(int)).max(), False, "<= 1 (OpenCV fixed-point rounding)")
        g8 = gray[:gray.shape[0] // 8 * 8, :gray.shape[1] // 8 * 8]
        for k in (2, 4, 8):
            add("M1", "data.downsample (img[::k, ::k])", "cv2.resize(INTER_NEAREST)", "-",
                np.abs(data.downsample(g8, k).astype(int) - cv2.resize(
                    g8, (g8.shape[1] // k, g8.shape[0] // k),
                    interpolation=cv2.INTER_NEAREST).astype(int)).max())
        for lv in (64, 8, 2):
            lut = ((np.arange(256) // (256 // lv)) * (256 // lv)).astype(np.uint8)
            add("M1", "data.quantize", "cv2.LUT", "-",
                np.abs(data.quantize(gray, lv).astype(int) - cv2.LUT(gray, lut)).max())
        # ---- M2
        k5 = np.random.default_rng(0).random((5, 5))
        add("M2", "enhancement.conv2d", "cv2.filter2D", "reflect = REFLECT_101",
            np.abs(enh.conv2d(gray, k5) - cv2.filter2D(f, -1, k5)).max(), False, "< 1e-9")
        add("M2", "enhancement.gaussian_kernel", "cv2.getGaussianKernel", "-",
            np.abs(enh.gaussian_kernel(5, 1.1)
                   - np.outer(*[cv2.getGaussianKernel(5, 1.1).ravel()] * 2)).max(),
            False, "< 1e-9")
        add("M2", "enhancement.gaussian_smooth (5x5)", "cv2.GaussianBlur", "REFLECT_101",
            np.abs(enh.gaussian_smooth(gray, 5).astype(int)
                   - cv2.GaussianBlur(gray, (5, 5), 0).astype(int)).max(), False,
            "<= 1 (OpenCV fixed-point arithmetic)")
        add("M2", "enhancement.hist_equalize", "cv2.equalizeHist", "-",
            np.abs(enh.hist_equalize(gray).astype(int) - cv2.equalizeHist(gray)
                   .astype(int)).max(), False, "<= 1 (rounding of the LUT)")
        for k in (3, 5):
            add("M2", "restoration.median_filter", "cv2.medianBlur", "edge = REPLICATE",
                np.abs(rest.median_filter(gray, k).astype(int)
                       - cv2.medianBlur(gray, k).astype(int)).max())
        se3 = np.ones((3, 3), np.uint8)
        add("M2", "restoration.max_filter (3x3)", "cv2.dilate (gray)", "reflect",
            np.abs(rest.max_filter(gray).astype(int) - cv2.dilate(gray, se3)).max())
        add("M2", "restoration.min_filter (3x3)", "cv2.erode (gray)", "reflect",
            np.abs(rest.min_filter(gray).astype(int) - cv2.erode(gray, se3)).max())
        add("M2", "restoration.arithmetic_mean (3x3)", "cv2.blur", "REFLECT_101",
            np.abs(rest.arithmetic_mean(gray).astype(int) - cv2.blur(gray, (3, 3))).max(),
            False, "<= 1 (rounding)")
        # ---- M3
        add("M3", "segmentation.sobel_x", "cv2.Sobel(dx=1)", "REFLECT_101",
            np.abs(seg.sobel_x(gray) - cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)).max(),
            False, "< 1e-9")
        add("M3", "segmentation.sobel_y", "cv2.Sobel(dy=1)", "REFLECT_101",
            np.abs(seg.sobel_y(gray) - cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)).max(),
            False, "< 1e-9")
        add("M3", "segmentation.laplacian", "cv2.Laplacian(ksize=1)", "REFLECT_101",
            np.abs(seg.laplacian(gray) - cv2.Laplacian(f, cv2.CV_64F, ksize=1)).max(),
            False, "< 1e-9")
        add("M3", "segmentation.otsu_threshold", "cv2.threshold(OTSU)", "-",
            abs(seg.otsu_threshold(gray) - cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)[0]))
        add("M3", "segmentation.otsu_threshold", "skimage threshold_otsu", "-",
            abs(seg.otsu_threshold(gray) - threshold_otsu(gray)))
        out_f, out_s, inner, _ = gaussian_freq_vs_spatial(gray)
        add("M3", "frequency Gaussian low-pass (D0 = 10 %)",
            "cv2.GaussianBlur, matched sigma", "zero padding (both)",
            np.abs(out_f - out_s)[inner].max(), False,
            "not bit-identical: kernel truncation and the periodic DFT")
        # ---- M4: on the real binary masks of Pipeline C
        _, st = run_config(gray, ref_cfg, return_stages=True)
        b = st["binary"] > 0
        b8 = st["binary"]
        for shape, w, h in (("rect", 17, 3), ("rect", 3, 3), ("ellipse", 9, 5)):
            se = mo.structuring_element(shape, w, h)
            u = se.astype(np.uint8)
            add("M4", "morphology.erode", "cv2.erode", "outside = 1",
                (mo.erode(b, se) != (cv2.erode(b8, u) > 0)).sum())
            add("M4", "morphology.dilate", "cv2.dilate", "outside = 0",
                (mo.dilate(b, se) != (cv2.dilate(b8, u) > 0)).sum())
            add("M4", "morphology.closing", "cv2.morphologyEx(CLOSE)", "as above",
                (mo.closing(b, se) != (cv2.morphologyEx(b8, cv2.MORPH_CLOSE, u) > 0)).sum())
            add("M4", "morphology.opening", "cv2.morphologyEx(OPEN)", "as above",
                (mo.opening(b, se) != (cv2.morphologyEx(b8, cv2.MORPH_OPEN, u) > 0)).sum())
        closed = cv2.morphologyEx(b8, cv2.MORPH_CLOSE, np.ones((3, 17), np.uint8)) > 0
        add("M4", "morphology.fill_holes", "scipy.ndimage.binary_fill_holes", "border = bg",
            (mo.fill_holes(closed) != ndimage.binary_fill_holes(closed)).sum())
        n, lab = mo.label_components(closed)
        n_cv, _, stats, _ = cv2.connectedComponentsWithStats(closed.astype(np.uint8),
                                                             connectivity=8)
        same_areas = sorted(np.bincount(lab.ravel())[1:]) == sorted(stats[1:, 4])
        add("M4", "morphology.label_components (8-conn.)", "cv2.connectedComponents",
            "-", abs(n - n_cv) + (0 if same_areas else 1), False,
            "same count and same object areas (label numbers may differ)")
    df = pd.DataFrame(rows.values())
    df["max_abs_diff"] = df.max_abs_diff.round(12)
    df["n_images"] = N_IMAGES
    df.to_csv(ROOT / "experiments" / "w12_numpy_vs_library.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 45):
        print(df[["owner", "numpy_function", "library", "max_abs_diff", "tolerance"]])
    # extra: the frequency vs spatial comparison in numbers
    gray = data.load_image(data.image_path(img_dir, names[0]), 400)[0]
    out_f, out_s, inner, (sx, sy) = gaussian_freq_vs_spatial(gray)
    print(f"freq vs spatial: sigma_x={sx:.2f}, sigma_y={sy:.2f}; interior max diff "
          f"{np.abs(out_f - out_s)[inner].max():.3f}, interior PSNR "
          f"{metrics.psnr(np.clip(out_f[inner], 0, 255), np.clip(out_s[inner], 0, 255)):.1f}"
          f" dB, whole-image max diff {np.abs(out_f - out_s).max():.3f}")


if __name__ == "__main__":
    main()
