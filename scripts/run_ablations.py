"""Week 13 ablations (W13-T1) on the DEV set. Each answers ONE question with everything
else fixed at the reference Pipeline C. Every run is logged (notes = 'ablation:A<n>')
and every ablation writes experiments/w13_<id>.csv.

Usage: python -m scripts.run_ablations [--only A1 A2 ...]

    A1 (M2) with vs without histogram equalization before the edge detector
    A2 (M2) mean vs median pre-filter under salt-and-pepper noise (3 seeds)
    A3 (M3) spatial vs frequency-domain smoothing
    A4 (M3) Sobel-x vs LoG, each with fixed / Otsu / adaptive threshold
    A5 (M4) with vs without morphology
    A6 (M4) opening-then-closing vs closing-then-opening
    A7 (M1) Hough: remove long straight lines before grouping
    A8 (M1) row edge linking vs morphological closing
    A9 (M2) inverse vs Wiener filtering of artificially blurred images (PSNR + IoU)
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data, metrics  # noqa: E402
from src import restoration as rest  # noqa: E402
from src.experiment_log import log_run  # noqa: E402
from src.pipeline import run_config  # noqa: E402
from scripts.run_studies import NOISE, OUT, REF, dev_images  # noqa: E402


def run(cfg, transform=None):
    """Run cfg on all dev images (optionally degraded): mean IoU, det rate, seconds."""
    ious, t0 = [], time.perf_counter()
    for _, gray, gt in dev_images():
        g = gray if transform is None else transform(gray)
        ious.append(metrics.image_iou(run_config(g, cfg), gt))
    ious = np.array(ious)
    return float(ious.mean()), float((ious >= .5).mean()), time.perf_counter() - t0


def ablation(aid, question, author, stage, variants, seeds=None, transform=None):
    """variants: [(label, change)]. With seeds, transform(gray, seed) degrades the input
    and the result is mean +- std over the seeds."""
    rows = []
    for label, change in variants:
        cfg = {**REF, **change}
        params = ", ".join(f"{k}={v}" for k, v in change.items()) or "reference"
        if seeds is None:
            m, d, sec = run(cfg)
            ms, ds = [m], [d]
        else:
            res = [run(cfg, lambda g, s=s: transform(g, s)) for s in seeds]
            ms, ds, sec = [r[0] for r in res], [r[1] for r in res], sum(r[2] for r in res)
        for i, (m, d) in enumerate(zip(ms, ds)):
            log_run(author=author, pipeline="C", stage=stage, method=label, params=params,
                    seed=0 if seeds is None else seeds[i], split="dev",
                    n_images=len(dev_images()), time_s=round(sec / len(ms), 2),
                    mean_iou=round(m, 4), det_rate=round(d, 4),
                    notes=f"ablation:{aid} {question}")
        rows.append(dict(ablation=aid, question=question, variant=label, params=params,
                         mean_iou=np.mean(ms), std_over_seeds=np.std(ms) if seeds else np.nan,
                         det_rate=np.mean(ds), ms_per_image=1000 * sec / len(ms)
                         / len(dev_images())))
        print(f"  {aid} {label:40s} IoU={np.mean(ms):.3f}"
              + (f" +- {np.std(ms):.3f}" if seeds else "") + f" det={100 * np.mean(ds):.1f}%")
    pd.DataFrame(rows).to_csv(OUT / f"w13_{aid}.csv", index=False)


def a1():
    ablation("A1", "does histogram equalization help?", "M2", "enhancement",
             [("without (reference)", {}), ("with equalization", {"enhance": "equalize"})])


def a2():
    sp = NOISE["salt_pepper"][1]  # middle level, p = 0.05
    ablation("A2", f"mean or median under salt-and-pepper p={sp}?", "M2", "restoration",
             [("noisy, no pre-filter", {}),
              ("noisy + mean 3x3", {"prefilter": "mean"}),
              ("noisy + median 3x3", {"prefilter": "median"})],
             seeds=NOISE["seeds"],
             transform=lambda g, s: data.degrade(g, "salt_pepper", sp, s))
    # PSNR of the two filters on the same noisy images (first 60 dev images, 3 seeds)
    rows = []
    for s in NOISE["seeds"]:
        for _, g, _ in dev_images()[:60]:
            n = data.degrade(g, "salt_pepper", sp, s)
            rows.append(dict(seed=s, noisy=metrics.psnr(g, n),
                             mean=metrics.psnr(g, rest.arithmetic_mean(n, 3)),
                             median=metrics.psnr(g, rest.median_filter(n, 3))))
    pd.DataFrame(rows).groupby("seed").mean().to_csv(OUT / "w13_A2_psnr.csv")


def a3():
    ablation("A3", "spatial or frequency-domain smoothing?", "M3", "smoothing",
             [("no smoothing", {"smooth": "none"}),
              ("spatial Gaussian 5x5 (reference)", {}),
              ("frequency Gaussian D0=20%", {"smooth": "frequency", "freq_kind": "gaussian",
                                             "d0_frac": 0.20}),
              ("frequency Butterworth D0=20%", {"smooth": "frequency",
                                                "freq_kind": "butterworth", "d0_frac": 0.20})])


def a4():
    v = []
    for e, en in (("Sobel-x", "sobel_x"), ("LoG", "log")):
        for t, tc in (("fixed t=100", {"threshold": "fixed", "t": 100}), ("Otsu", {}),
                      ("adaptive", {"threshold": "adaptive"})):
            v.append((f"{e} + {t}", {"edge": en, **tc}))
    ablation("A4", "Sobel-x or LoG, and which threshold?", "M3", "edges", v)


def a5():
    ablation("A5", "is morphology needed?", "M4", "morphology",
             [("with morphology (reference)", {}),
              ("no closing/opening, same rules + score", {"closings": [None],
                                                          "open_size": 0}),
              ("no morphology, largest object (= B's selection)",
               {"closings": [None], "open_size": 0, "select": "largest",
                "thresh_mult": [1.0]})])


def a6():
    ablation("A6", "close then open, or open then close?", "M4", "morphology",
             [("closing then opening (reference)", {}),
              ("opening then closing", {"order": "open_close"})])


def a7():
    ablation("A7", "does removing long Hough lines help?", "M1", "edges",
             [("no line removal (reference)", {}),
              ("remove lines > 0.6 H", {"remove_lines": 0.6}),
              ("remove lines > 0.4 H", {"remove_lines": 0.4})])


def a8():
    ablation("A8", "row edge linking or morphological closing?", "M1", "morphology",
             [("closing 9/17/31 (reference)", {}),
              ("row linking, gaps <= 8 px", {"closings": [None], "link_gap": 8}),
              ("row linking, gaps <= 16 px", {"closings": [None], "link_gap": 16}),
              ("row linking 8 + closing", {"link_gap": 8})])


def a9():
    """Blur dev images with a known PSF + mild noise, restore, compare PSNR and IoU."""
    imgs = dev_images()[:60]
    cases = (("gaussian PSF sigma=2", rest.gaussian_psf(15, 2.0)),
             ("motion 9 px", rest.motion_psf(9)))
    rows = []
    for cname, psf in cases:
        for s in NOISE["seeds"]:
            rng = np.random.default_rng(s)
            for _, g, _ in imgs:
                b = np.clip(rest.blur(g, psf) + rng.normal(0, 2, g.shape), 0, 255)
                b8 = np.round(b).astype(np.uint8)
                r = dict(psf=cname, seed=s, blurred=metrics.psnr(g, b8))
                r["inverse"] = metrics.psnr(g, rest.inverse_filter(b8, psf, 0.1))
                for k in (0.001, 0.01, 0.05):
                    r[f"wiener K={k}"] = metrics.psnr(g, rest.wiener_filter(b8, psf, k))
                rows.append(r)
    df = pd.DataFrame(rows)
    df.groupby(["psf", "seed"]).mean(numeric_only=True).to_csv(OUT / "w13_A9_psnr.csv")
    for col in [c for c in df.columns if c not in ("psf", "seed")]:
        for cname, _ in cases:
            log_run(author="M2", pipeline="restoration", stage="deblur", method=col,
                    params=f"psf={cname}, noise sigma=2", seed="0,1,2", split="dev",
                    n_images=len(imgs), psnr=round(df[df.psf == cname][col].mean(), 3),
                    notes="ablation:A9 inverse or Wiener on blurred images?")
    # IoU of Pipeline C on motion-blurred images, without and with Wiener (K = 0.01)
    psf = rest.motion_psf(9)

    def blurred(g, s, restore):
        rng = np.random.default_rng(s)
        b = np.round(np.clip(rest.blur(g, psf) + rng.normal(0, 2, g.shape), 0, 255))
        b = b.astype(np.uint8)
        return rest.wiener_filter(b, psf, 0.01) if restore else b

    out = []
    for label, restore in (("motion-blurred input", False), ("blurred + Wiener K=0.01", True)):
        res = [run(REF, lambda g, s=s: blurred(g, s, restore)) for s in NOISE["seeds"]]
        ms = [r[0] for r in res]
        out.append(dict(variant=label, mean_iou=np.mean(ms), std_over_seeds=np.std(ms),
                        det_rate=np.mean([r[1] for r in res])))
        for s, r in zip(NOISE["seeds"], res):
            log_run(author="M2", pipeline="C", stage="deblur", method=label,
                    params="psf=motion 9 px, noise sigma=2, wiener K=0.01", seed=s,
                    split="dev", n_images=len(dev_images()), time_s=round(r[2], 2),
                    mean_iou=round(r[0], 4), det_rate=round(r[1], 4),
                    notes="ablation:A9 inverse or Wiener on blurred images?")
        print(f"  A9 {label:40s} IoU={np.mean(ms):.3f} +- {np.std(ms):.3f}")
    clean = run(REF)
    out.insert(0, dict(variant="clean input (reference)", mean_iou=clean[0],
                       std_over_seeds=0.0, det_rate=clean[1]))
    pd.DataFrame(out).to_csv(OUT / "w13_A9_iou.csv", index=False)


ALL = dict(A1=a1, A2=a2, A3=a3, A4=a4, A5=a5, A6=a6, A7=a7, A8=a8, A9=a9)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=list(ALL))
    for k in ap.parse_args().only:
        print(f"[{k}]")
        ALL[k]()
