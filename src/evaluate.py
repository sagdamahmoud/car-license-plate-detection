"""Run a config on a split: per-image IoU and a summary (used by scripts/run_dev.py)."""
import time
from pathlib import Path

import numpy as np
import yaml

from src.data import (annotation_path, find_dataset, image_path, load_boxes,
                      load_image, read_split)
from src.metrics import image_iou
from src.pipeline import run_config

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits"


def load_config(path):
    """Read a YAML config into a dict."""
    with open(path) as f:
        return yaml.safe_load(f)


def evaluate(cfg, split="dev", data_root=DATA, split_dir=SPLITS, limit=None,
             transform=None):
    """Run cfg on every image of the split. Returns a list of per-image rows.

    transform(gray) -> gray can degrade the image (robustness study).
    """
    img_dir, ann_dir = find_dataset(data_root)
    names = read_split(split_dir, split)[:limit]
    rows = []
    for name in names:
        gray, _, scale = load_image(image_path(img_dir, name), cfg.get("width"))
        gt = load_boxes(annotation_path(ann_dir, name), scale)
        if transform is not None:
            gray = transform(gray)
        t0 = time.perf_counter()
        box = run_config(gray, cfg)
        rows.append(dict(image=name, n_plates=len(gt), pred=box, gt=gt,
                         iou=image_iou(box, gt), time_s=time.perf_counter() - t0,
                         scale=scale))
    return rows


def summarize(rows):
    """mean, std, best, worst IoU, detection rate (IoU >= 0.5), total time."""
    iou = np.array([r["iou"] for r in rows])
    return dict(n=len(rows), mean_iou=float(iou.mean()), std_iou=float(iou.std()),
                best=float(iou.max()), worst=float(iou.min()),
                det_rate=float((iou >= 0.5).mean()),
                time_s=float(sum(r["time_s"] for r in rows)))
