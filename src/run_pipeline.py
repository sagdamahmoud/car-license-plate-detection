"""Single entry point (spec 3.7): raw image file -> output image + decision.

Usage: python -m src.run_pipeline path/to/car.png [configs/final.yaml] [--out out.png]
"""
import argparse
import time

import cv2

from src.data import load_image
from src.evaluate import load_config
from src.pipeline import run_config


def run_pipeline(path, config_path="configs/final.yaml"):
    """Return (rgb with the box drawn, decision dict, stages).

    decision: plate_found, box in ORIGINAL pixels, total and per-stage time (ms).
    """
    cfg = load_config(config_path)
    t0 = time.perf_counter()
    gray, rgb, scale = load_image(path, width=cfg.get("width"))
    box, stages = run_config(gray, cfg, return_stages=True)
    out = rgb.copy()
    box_orig = None
    if box is not None:
        cv2.rectangle(out, box[:2], (box[2] - 1, box[3] - 1), (0, 255, 0), 2)
        box_orig = tuple(round(v / scale) for v in box)  # back to original pixels
    decision = {"plate_found": box is not None, "box_original_px": box_orig,
                "n_candidates": len(stages.get("candidates", [])),
                "time_ms": round(1000 * (time.perf_counter() - t0), 2),
                "stage_ms": {k: round(v, 2) for k, v in stages.get("times_ms", {}).items()}}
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
