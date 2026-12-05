"""Single entry point (spec 3.7): raw image file -> output image + decision.

Usage: python -m src.run_pipeline path/to/car.png [configs/final.yaml] [--out out.png]
"""
import argparse
import time

import cv2
import numpy as np

from src import morphology as mo
from src.data import load_image
from src.evaluate import load_config
from src.pipeline import run_config


def plate_outline(opened, box):
    """Boundary (A minus its erosion) of the largest object inside the chosen box."""
    x1, y1, x2, y2 = box
    crop = opened[y1:y2, x1:x2] > 0
    n, lab = mo.label_components(crop)
    if n < 2:
        return np.zeros(opened.shape, bool)
    largest = lab == 1 + np.argmax(np.bincount(lab.ravel())[1:])
    out = np.zeros(opened.shape, bool)
    out[y1:y2, x1:x2] = mo.boundary(largest)
    return out


def run_pipeline(path, config_path="configs/final.yaml"):
    """Return (rgb with the box and the plate outline drawn, decision dict, stages).

    decision: plate_found, box in ORIGINAL pixels, total and per-stage time (ms).
    stages: every intermediate image of the pipeline + 'candidates' (RGB with all
    candidate boxes) + 'outline' (boundary of the chosen object).
    """
    cfg = load_config(config_path)
    t0 = time.perf_counter()
    t_load = time.perf_counter()
    gray, rgb, scale = load_image(path, width=cfg.get("width"))
    load_ms = 1000 * (time.perf_counter() - t_load)
    box, stages = run_config(gray, cfg, return_stages=True)
    out = rgb.copy()
    cand = rgb.copy()
    for c in stages.get("candidates", []):
        cv2.rectangle(cand, c[:2], (c[2] - 1, c[3] - 1), (255, 200, 0), 1)
    stages["candidates_img"] = cand
    box_orig = None
    if box is not None:
        cv2.rectangle(out, box[:2], (box[2] - 1, box[3] - 1), (0, 255, 0), 2)
        outline = plate_outline(stages["opened"], box)
        out[outline] = (255, 0, 0)
        stages["outline"] = np.where(outline, 255, 0).astype(np.uint8)
        box_orig = tuple(round(v / scale) for v in box)  # back to original pixels
    stage_ms = {"load": round(load_ms, 2)}
    stage_ms.update({k: round(v, 2) for k, v in stages.get("times_ms", {}).items()})
    decision = {"plate_found": box is not None, "box_original_px": box_orig,
                "box_working_px": box, "scale": round(scale, 4),
                "n_candidates": len(stages.get("candidates", [])),
                "time_ms": round(1000 * (time.perf_counter() - t0), 2),
                "stage_ms": stage_ms}
    return out, decision, stages


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("config", nargs="?", default="configs/final.yaml")
    ap.add_argument("--out", default="output.png")
    a = ap.parse_args()
    img, dec, _ = run_pipeline(a.image, a.config)
    cv2.imwrite(a.out, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print(dec)
