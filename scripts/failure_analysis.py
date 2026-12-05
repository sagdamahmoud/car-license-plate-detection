"""W13-T5: stage-by-stage diagnosis of every test image the FINAL pipeline gets wrong
(IoU < 0.5), using src.evaluate.diagnose_failure, plus one stage figure per 6 failures.
Reads the frozen config; changes nothing. For each failure it asks, in pipeline order,
where the plate was lost:

  1. several_plates      the image has more than one GT plate (one box is returned)
  2. no_edges            less than 10 % of the plate's box is in the thresholded
                         edge map (low contrast / blur / tiny plate)
  3. fragmented          edges exist, but no object of any mask covers the plate
                         (best object IoU < 0.5 BEFORE the rules): strokes not joined
  4. merged              an object contains the plate centre but is much bigger
                         (plate glued to bumper, grille, text, background)
  5. rejected_by_rules   an object matches the plate (IoU >= 0.5) but fails a rule
                         (area / aspect / extent; the rule is recorded)
  6. selection_error     a valid candidate matches the plate but another one scored
                         higher (what won is recorded)
Plus descriptors (plate height in px, contrast, |Gx| ratio, close-up / small) used for
the report's category table. A human confirms each category on the stage figures.

Outputs: experiments/test_failures.csv, experiments/figures/w13/failures_*.png
Usage: python -m scripts.failure_analysis
"""
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data  # noqa: E402
from src.evaluate import DATA, ROOT, SPLITS, diagnose_failure, load_config  # noqa: E402

FIG = ROOT / "experiments" / "figures" / "w13"


def diagnose(name, cfg, img_dir, ann_dir):
    """Load one image + GT at the working width and run src.evaluate.diagnose_failure."""
    gray, rgb, scale = data.load_image(data.image_path(img_dir, name), cfg["width"])
    gt = data.load_boxes(data.annotation_path(ann_dir, name), scale)
    d, st = diagnose_failure(gray, gt, cfg)
    return dict(image=name, **d), (gray, rgb, gt, d["pred"], st)


def stage_figure(items, path, title):
    """One row per image: input+boxes, smooth, edges, binary, union of masks, candidates."""
    fig, axes = plt.subplots(len(items), 6, figsize=(19, 2.9 * len(items)))
    axes = np.atleast_2d(axes)
    for row, (d, (gray, rgb, gt, box, st)) in zip(axes, items):
        out = rgb.copy()
        for b in gt:
            cv2.rectangle(out, b[:2], (b[2] - 1, b[3] - 1), (255, 0, 0), 2)
        if box:
            cv2.rectangle(out, box[:2], (box[2] - 1, box[3] - 1), (0, 255, 0), 2)
        cands = rgb.copy()
        for c in st["candidates"]:
            cv2.rectangle(cands, c[:2], (c[2] - 1, c[3] - 1), (255, 200, 0), 1)
        ims = [(out, f"{d['image']} IoU {d['iou']:.2f} | {d['stage_category']}"),
               (st["smooth"], "smoothed"), (st["edges"], "|Gx| edges"),
               (st["binary"], f"binary t (plate covered {100 * d['edge_cover']:.0f} %)"),
               (st["opened"], "union of the 9 masks"),
               (cands, f"{d['n_candidates']} candidates (yellow)")]
        for ax, (im, t) in zip(row, ims):
            ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
            ax.set_title(t, fontsize=8)
            ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=80, bbox_inches="tight")
    plt.close(fig)


def main(split="test", cfg_change=None, tag=""):
    """Diagnose the failures of the final config (optionally changed) on a split."""
    cfg = {**load_config(ROOT / "configs" / "final.yaml"), **(cfg_change or {})}
    img_dir, ann_dir = data.find_dataset(DATA)
    FIG.mkdir(parents=True, exist_ok=True)
    rows, keep = [], {}
    for n in data.read_split(SPLITS, split):
        d, extra = diagnose(n, cfg, img_dir, ann_dir)
        if d["iou"] < 0.5:
            rows.append(d)
            keep[n] = (d, extra)
    df = pd.DataFrame(rows).sort_values(["iou", "best_candidate_iou"])
    df.to_csv(ROOT / "experiments" / f"{split}_failures{tag}.csv", index=False)
    print(f"{len(df)} {split} failures (IoU < 0.5)")
    print(df.stage_category.value_counts().to_string())
    print(df.groupby("stage_category").size_class.value_counts().unstack(fill_value=0))
    print(df[df.rule_broken != ""].rule_broken.value_counts().to_string())
    if split != "test" or tag:
        return df
    order = list(df.image)
    for i in range(0, len(order), 6):  # every failure gets a stage figure
        part = [keep[n] for n in order[i:i + 6]]
        stage_figure(part, FIG / f"failures_{i // 6 + 1:02d}.png",
                     f"Test failures {i + 1}-{i + len(part)} of {len(order)} (worst first)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    main(ap.parse_args().split)
