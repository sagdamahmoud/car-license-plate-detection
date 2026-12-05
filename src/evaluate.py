"""Run a config on a split: per-image IoU, summary and the test-set guard.

Usage: python -m src.evaluate --config configs/final.yaml --split test --all
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import yaml

from src.experiment_log import log_run
from src.data import (annotation_path, find_dataset, image_path, load_boxes,
                      load_image, read_split)
from src import morphology as mo
from src.metrics import box_iou, image_iou
from src.pipeline import run_config

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits"
CONFIGS = ["baseline_trivial", "baseline_simple", "pipeline_a", "pipeline_b",
           "pipeline_c", "final"]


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
        box, st = run_config(gray, cfg, return_stages=True)
        dt = time.perf_counter() - t0
        n_obj = (mo.label_components(st["opened"] > 0)[0] - 1) if "opened" in st else 0
        rows.append(dict(image=name, n_plates=len(gt), pred=box, gt=gt,
                         iou=image_iou(box, gt), time_s=dt, scale=scale,
                         n_objects=int(n_obj), n_candidates=len(st.get("candidates", [])),
                         score=(mo.plate_score(gray, box, cfg.get("score", "trans_contrast"))
                                if box is not None and cfg.get("select") == "rules" else None),
                         plates_found=sum(box is not None and box_iou(box, g) >= 0.5
                                          for g in gt),
                         stage_ms=st.get("times_ms", {}),
                         img_h=gray.shape[0], img_w=gray.shape[1],
                         mean_gray=float(gray.mean()), std_gray=float(gray.std())))
    return rows


def summarize(rows):
    """mean, std, best, worst IoU, detection rate (IoU >= 0.5), total time."""
    iou = np.array([r["iou"] for r in rows])
    return dict(n=len(rows), mean_iou=float(iou.mean()), std_iou=float(iou.std()),
                best=float(iou.max()), worst=float(iou.min()),
                det_rate=float((iou >= 0.5).mean()),
                time_s=float(sum(r["time_s"] for r in rows)))


def write_rows(rows, path, label):
    """Append per-image rows (one block per pipeline label) to a CSV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["pipeline", "image", "n_plates", "pred_box", "gt_boxes", "iou",
                        "plates_found", "time_s"])
        for r in rows:
            w.writerow([label, r["image"], r["n_plates"], r["pred"], r["gt"],
                        f"{r['iou']:.4f}", r.get("plates_found", ""), f"{r['time_s']:.4f}"])


def main():
    """CLI. The test split is only allowed for final.yaml or --all (run ONCE)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/final.yaml")
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--all", action="store_true", help="baselines, A, B, C, final")
    ap.add_argument("--out", default="experiments/test_per_image.csv")
    a = ap.parse_args()
    if a.split == "test" and not (a.all or Path(a.config).name == "final.yaml"):
        raise SystemExit("The test set is only for configs/final.yaml (or --all).")
    if a.split == "test" and not load_config(ROOT / "configs" / "final.yaml").get("frozen"):
        raise SystemExit("configs/final.yaml is not frozen yet (frozen: false). "
                         "Choose and freeze it on dev first (W13-T2).")
    todo = ([(c, ROOT / "configs" / f"{c}.yaml") for c in CONFIGS] if a.all
            else [(Path(a.config).stem, a.config)])
    out = Path(a.out)
    if out.exists():
        out.unlink()  # one clean table per run
    for label, path in todo:
        rows = evaluate(load_config(path), a.split)
        write_rows(rows, out, label)
        s = summarize(rows)
        log_run(author="M4", pipeline=label, stage="full", method=label,
                params=str(path), seed=0, split=a.split, n_images=s["n"],
                time_s=round(s["time_s"], 2), mean_iou=round(s["mean_iou"], 4),
                det_rate=round(s["det_rate"], 4), notes=f"evaluation on {a.split}")
        print(f"{label:16s} n={s['n']} mean IoU={s['mean_iou']:.3f} "
              f"std={s['std_iou']:.3f} best={s['best']:.2f} worst={s['worst']:.2f} "
              f"det={100 * s['det_rate']:.1f}%")


if __name__ == "__main__":
    main()
