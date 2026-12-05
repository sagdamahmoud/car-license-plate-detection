"""Week 11-12 studies on the DEV set, one factor at a time from a reference config.

Every run appends one row to experiments/log.csv and every study writes its own
table experiments/w12_<study>.csv. The test split is never read here.

Usage:
    python -m scripts.run_studies --study all
    python -m scripts.run_studies --study pipelines enhancement smoothing ...

Studies (owner):
    pipelines       M1  baselines are in the log already; A, B, C reference
    design          M1  how Pipeline C got from the first draft to the reference
    enhancement     M2  point operations / equalization / black-hat before the edges
    sharpening      M2  Laplacian and gradient sharpening before the edges
    smoothing_psnr  M2  mean vs Gaussian vs median, 3x3, under each noise type (PSNR)
    kernel_size     M2  smoothing kernel 3 / 5 / 7: PSNR and Pipeline C IoU
    smoothing_iou   M2  smoothing filter inside Pipeline C (none/mean/Gaussian/median)
    restoration     M2  9 restoration filters x 4 noise types x 3 levels (MSE, PSNR)
    frequency       M3  ideal / Butterworth / Gaussian low-pass x 3 cutoffs D0
    detectors       M3  Roberts, Prewitt, Sobel magnitude, Sobel-x, Laplacian, LoG
    thresholds      M3  fixed vs Otsu vs adaptive Gaussian
    morphology      M4  closing SE width (3) and shape (2), multi-scale, holes, opening
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data, frequency, metrics  # noqa: E402
from src import enhancement as enh  # noqa: E402
from src import restoration as rest  # noqa: E402
from src.evaluate import DATA, ROOT, SPLITS, load_config  # noqa: E402
from src.experiment_log import log_run  # noqa: E402
from src.pipeline import run_config  # noqa: E402

OUT = ROOT / "experiments"
REF = load_config(ROOT / "configs" / "pipeline_c.yaml")
NOISE = load_config(ROOT / "configs" / "noise.yaml")
_CACHE = {}


def dev_images(width=400):
    """[(name, gray uint8 at width W, GT boxes at W)] for every dev image (cached)."""
    if width not in _CACHE:
        img_dir, ann_dir = data.find_dataset(DATA)
        rows = []
        for name in data.read_split(SPLITS, "dev"):
            gray, _, scale = data.load_image(data.image_path(img_dir, name), width)
            rows.append((name, gray, data.load_boxes(data.annotation_path(ann_dir, name),
                                                     scale)))
        _CACHE[width] = rows
    return _CACHE[width]


def run_dev(cfg):
    """Run a config on every dev image: (mean IoU, detection rate, seconds, per-image)."""
    ious, t0 = [], time.perf_counter()
    for _, gray, gt in dev_images(cfg.get("width", 400)):
        ious.append(metrics.image_iou(run_config(gray, cfg), gt))
    ious = np.array(ious)
    return float(ious.mean()), float((ious >= 0.5).mean()), time.perf_counter() - t0, ious


def iou_study(name, author, stage, variants, pipeline="C", base=None):
    """One row per variant: the reference config with `change` applied."""
    base = REF if base is None else base
    rows = []
    for label, change in variants:
        cfg = {**base, **change}
        m, d, sec, _ = run_dev(cfg)
        params = ", ".join(f"{k}={v}" for k, v in change.items()) or "reference"
        log_run(author=author, pipeline=pipeline, stage=stage, method=label, params=params,
                seed=0, split="dev", n_images=len(dev_images()), time_s=round(sec, 2),
                mean_iou=round(m, 4), det_rate=round(d, 4), notes=f"study:{name}")
        rows.append(dict(study=name, method=label, params=params, mean_iou=m, det_rate=d,
                         ms_per_image=1000 * sec / len(dev_images())))
        print(f"  {name:12s} {label:28s} IoU={m:.3f} det={100 * d:5.1f}%")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"w12_{name}.csv", index=False)
    return df


# ---------------------------------------------------------------- M1
def study_pipelines():
    """Pipelines A, B and the reference C on dev."""
    rows = []
    for p in ("pipeline_a", "pipeline_b", "pipeline_c"):
        cfg = load_config(ROOT / "configs" / f"{p}.yaml")
        m, d, sec, _ = run_dev(cfg)
        log_run(author="M1", pipeline=p[-1].upper(), stage="full", method=p,
                params=f"configs/{p}.yaml", seed=0, split="dev",
                n_images=len(dev_images()), time_s=round(sec, 2), mean_iou=round(m, 4),
                det_rate=round(d, 4), notes="study:pipelines")
        rows.append(dict(study="pipelines", method=p, mean_iou=m, det_rate=d,
                         ms_per_image=1000 * sec / len(dev_images())))
        print(f"  {p}: IoU={m:.3f} det={100 * d:.1f}%")
    pd.DataFrame(rows).to_csv(OUT / "w12_pipelines.csv", index=False)


def study_design():
    """Design history of Pipeline C, from the first draft to the reference."""
    draft = dict(edge_norm="max", thresh_mult=[1.0], closings=[[17, 3]],
                 score="density_extent")
    steps = [
        ("0 first draft", draft),
        ("1 + edge scale p99.5", {**draft, "edge_norm": "p99.5"}),
        ("2 + transitions x contrast score", {**draft, "edge_norm": "p99.5",
                                              "score": "trans_contrast"}),
        ("3 + 3 threshold levels", {**draft, "edge_norm": "p99.5",
                                    "score": "trans_contrast",
                                    "thresh_mult": [1.0, 1.5, 2.0]}),
        ("4 + 3 closing widths (reference)", {}),
    ]
    iou_study("design", "M1", "design", steps)
    # candidate ceiling: how often does ANY candidate overlap the plate?
    rows = []
    for label, change in steps:
        cfg = {**REF, **change}
        best = []
        for _, gray, gt in dev_images():
            _, st = run_config(gray, cfg, return_stages=True)
            best.append(max([metrics.image_iou(b, gt) for b in st["candidates"]],
                            default=0.0))
        best = np.array(best)
        rows.append(dict(method=label, ceiling_iou=best.mean(),
                         ceiling_det=(best >= 0.5).mean()))
    pd.DataFrame(rows).to_csv(OUT / "w12_design_ceiling.csv", index=False)


# ---------------------------------------------------------------- M2
def study_enhancement():
    """Point operations and histogram equalization before the edge detector."""
    variants = [("none (reference)", {}), ("negative", {"enhance": "negative"}),
                ("log", {"enhance": "log"}), ("gamma 0.5", {"enhance": "gamma", "gamma": 0.5}),
                ("gamma 1.5", {"enhance": "gamma", "gamma": 1.5}),
                ("contrast stretch 1-99%", {"enhance": "stretch"}),
                ("histogram equalization", {"enhance": "equalize"}),
                ("black-hat 15x5", {"enhance": "blackhat", "bh_se": [15, 5]})]
    iou_study("enhancement", "M2", "enhancement", variants)


def study_sharpening():
    """Spec 3.4: Laplacian and gradient sharpening before the edge detector (added in the
    final review; the other enhancement methods are in study_enhancement)."""
    iou_study("sharpening", "M2", "enhancement",
              [("none (reference)", {}),
               ("Laplacian sharpening c=1", {"enhance": "laplacian_sharpen",
                                             "sharpen_c": 1.0}),
               ("gradient sharpening alpha=0.5", {"enhance": "gradient_sharpen",
                                                  "sharpen_alpha": 0.5})])


def _psnr_grid(name, filters, kinds, levels_idx, sizes, n_images=None):
    """Mean PSNR / MSE of each filter on degraded dev images (fixed seed 0)."""
    rows = []
    imgs = dev_images()[:n_images]
    for kind in kinds:
        for li in levels_idx:
            level = NOISE[kind][li]
            noisy = [(g, data.degrade(g, kind, level, seed=0)) for _, g, _ in imgs]
            base_psnr = np.mean([metrics.psnr(g, n) for g, n in noisy])
            rows.append(dict(noise=kind, level=level, filter="(no filter)", size=0,
                             psnr=base_psnr,
                             mse=np.mean([metrics.mse(g, n) for g, n in noisy])))
            for fname, fn in filters.items():
                for k in sizes:
                    t0 = time.perf_counter()
                    outs = [fn(n, k) for _, n in noisy]
                    sec = time.perf_counter() - t0
                    p = np.mean([metrics.psnr(g, o) for (g, _), o in zip(noisy, outs)])
                    e = np.mean([metrics.mse(g, o) for (g, _), o in zip(noisy, outs)])
                    rows.append(dict(noise=kind, level=level, filter=fname, size=k,
                                     psnr=p, mse=e))
                    log_run(author="M2", pipeline="restoration", stage=name,
                            method=fname, params=f"noise={kind}, level={level}, k={k}",
                            seed=0, split="dev", n_images=len(imgs),
                            time_s=round(sec, 2), psnr=round(p, 3), notes=f"study:{name}")
            print(f"  {name}: {kind} {level} done")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"w12_{name}.csv", index=False)
    return df


SMOOTHERS = {"mean": enh.mean_smooth, "gaussian": enh.gaussian_smooth,
             "median": rest.median_filter}


def study_smoothing_psnr():
    """Spec 3.4: choose the smoothing filter from evidence, per noise type (3x3)."""
    _psnr_grid("smoothing_psnr", SMOOTHERS, ("gaussian", "salt_pepper", "speckle",
                                             "poisson"), (1,), (3,))


def study_kernel_size():
    """Spec 3.5: kernel size 3 / 5 / 7 (PSNR at the middle noise level + IoU)."""
    _psnr_grid("kernel_size_psnr", SMOOTHERS, ("gaussian", "salt_pepper"), (1,),
               (3, 5, 7))
    iou_study("kernel_size", "M2", "smoothing",
              [(f"gaussian {k}x{k}", {"smooth": "gaussian", "ksize": k}) for k in (3, 5, 7)])


def study_smoothing_iou():
    """Which smoothing filter helps the detector on the clean dev images."""
    iou_study("smoothing_iou", "M2", "smoothing",
              [("none", {"smooth": "none"}), ("mean 5x5", {"smooth": "mean"}),
               ("gaussian 5x5 (reference)", {}), ("median 5x5", {"smooth": "median"})])


def study_restoration():
    """Spec 3.4: all mean-type and order-statistic filters, 4 noise models, 3 levels."""
    filters = {k: (lambda f: (lambda img, size: f(img, size)))(f)
               for k, f in rest.FILTERS.items()}
    filters["contraharmonic Q=+1.5"] = lambda img, size: rest.contraharmonic_mean(
        img, size, 1.5)
    filters["contraharmonic Q=-1.5"] = lambda img, size: rest.contraharmonic_mean(
        img, size, -1.5)
    del filters["contraharmonic"]
    _psnr_grid("restoration", filters, ("gaussian", "salt_pepper", "speckle", "poisson"),
               (0, 1, 2), (3,), n_images=60)


# ---------------------------------------------------------------- M3
def study_frequency():
    """Low-pass in the frequency domain instead of spatial smoothing, 3 kinds x 3 D0."""
    variants = []
    for kind in ("ideal", "butterworth", "gaussian"):
        for d0 in (0.05, 0.10, 0.20):
            variants.append((f"{kind} D0={int(100 * d0)}%",
                             {"smooth": "frequency", "freq_kind": kind, "d0_frac": d0,
                              "freq_order": 2}))
    iou_study("frequency", "M3", "frequency", variants)
    # PSNR of the same filters against the clean image under Gaussian noise sigma 20
    rows = []
    imgs = dev_images()[:40]
    for kind in ("ideal", "butterworth", "gaussian"):
        for d0 in (0.05, 0.10, 0.20):
            p = np.mean([metrics.psnr(g, frequency.lowpass_u8(
                data.degrade(g, "gaussian", 20, 0), kind, d0)) for _, g, _ in imgs])
            rows.append(dict(kind=kind, d0_frac=d0, psnr=p))
            log_run(author="M3", pipeline="restoration", stage="frequency", method=kind,
                    params=f"d0={d0} of padded width, noise=gaussian 20", seed=0,
                    split="dev", n_images=len(imgs), psnr=round(p, 3),
                    notes="study:frequency_psnr")
    pd.DataFrame(rows).to_csv(OUT / "w12_frequency_psnr.csv", index=False)


def study_detectors():
    """Edge detector inside Pipeline C, everything else at the reference."""
    iou_study("detectors", "M3", "edges",
              [("Roberts", {"edge": "roberts"}), ("Prewitt", {"edge": "prewitt"}),
               ("Sobel magnitude", {"edge": "sobel_mag"}),
               ("Sobel-x (reference)", {}), ("Laplacian", {"edge": "laplacian"}),
               ("LoG sigma 1.4", {"edge": "log", "log_sigma": 1.4})])


def study_thresholds():
    """Threshold method inside Pipeline C."""
    iou_study("thresholds", "M3", "threshold",
              [("global fixed t=100", {"threshold": "fixed", "t": 100}),
               ("Otsu (reference)", {}),
               ("adaptive Gaussian 31, C=-5", {"threshold": "adaptive"})])


# ---------------------------------------------------------------- M4
def study_morphology():
    """Closing SE width (3) and shape (2), multi-scale, hole filling, opening."""
    iou_study("se_size", "M4", "morphology",
              [(f"single rect {w}x3", {"closings": [[w, 3]]}) for w in (11, 17, 23)]
              + [("multi-scale 9/17/31 (reference)", {})])
    iou_study("se_shape", "M4", "morphology",
              [("rect (reference)", {}), ("ellipse", {"se_shape": "ellipse"}),
               ("single rect 17x3", {"closings": [[17, 3]]}),
               ("single ellipse 17x3", {"closings": [[17, 3]], "se_shape": "ellipse"})])
    iou_study("morph_steps", "M4", "morphology",
              [("reference (no hole filling)", {}),
               ("+ hole filling", {"fill_holes": True}),
               ("+ remove objects < 30 px", {"min_area": 30}),
               ("no opening", {"open_size": 0}),
               ("opening 5x5", {"open_size": 5}),
               ("no morphology (closing off, opening off)",
                {"closings": [None], "open_size": 0})])


STUDIES = {"pipelines": study_pipelines, "design": study_design,
           "enhancement": study_enhancement, "sharpening": study_sharpening,
           "smoothing_psnr": study_smoothing_psnr,
           "kernel_size": study_kernel_size, "smoothing_iou": study_smoothing_iou,
           "restoration": study_restoration, "frequency": study_frequency,
           "detectors": study_detectors, "thresholds": study_thresholds,
           "morphology": study_morphology}


def main():
    """CLI: run the named studies (or all of them)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", nargs="+", default=["all"])
    names = ap.parse_args().study
    names = list(STUDIES) if names == ["all"] else names
    print("reference:", yaml.safe_dump(REF, default_flow_style=True).strip())
    for n in names:
        print(f"[{n}]")
        STUDIES[n]()


if __name__ == "__main__":
    main()
