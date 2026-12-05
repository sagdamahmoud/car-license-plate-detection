"""Run a config on a split, per-image IoU, summary, failure-analysis helpers.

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
from src.pipeline import _binaries, _clean, _closings, run_config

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


def duplicate_groups_of(names, split_dir=SPLITS):
    """Map image -> group id (copies of one photo share an id), from
    data/splits/duplicate_groups.txt; images without copies are their own group."""
    gid = {n: n for n in names}
    path = Path(split_dir) / "duplicate_groups.txt"
    if path.exists():
        for line in path.read_text().splitlines():
            for n in line.split():
                if n in gid:
                    gid[n] = line.split()[0]
    return gid


def summarize_full(rows, split_dir=SPLITS):
    """summarize() + best/worst image names, the unique-photo line and per-plate recall.

    unique_*: each photo counts once (mean IoU over its copies, then over photos).
    plate_recall: GT plates matched by the predicted box with IoU >= 0.5 / all plates.
    """
    s = summarize(rows)
    best = max(rows, key=lambda r: r["iou"])
    worst = min(rows, key=lambda r: r["iou"])
    gid = duplicate_groups_of([r["image"] for r in rows], split_dir)
    per_photo = {}
    for r in rows:
        per_photo.setdefault(gid[r["image"]], []).append(r["iou"])
    u = np.array([np.mean(v) for v in per_photo.values()])
    s.update(best_image=best["image"], worst_image=worst["image"],
             n_unique=len(u), unique_mean_iou=float(u.mean()),
             unique_det_rate=float((u >= 0.5).mean()),
             n_plates=sum(r["n_plates"] for r in rows),
             plates_found=sum(r.get("plates_found", 0) for r in rows))
    s["plate_recall"] = s["plates_found"] / s["n_plates"]
    s["ms_per_image"] = 1000 * s["time_s"] / s["n"]
    return s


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


def failure_type(r):
    """Geometric failure type of one per-image row, for ANY pipeline (IoU < 0.5).

    no_prediction: no box; too_large: the box is > 4x the plate (car body, sky, road);
    elsewhere: the box does not touch the plate; off_target: it overlaps the plate but is
    shifted, too small or too large; ok: IoU >= 0.5.
    """
    if r["iou"] >= 0.5:
        return "ok"
    if r["pred"] is None:
        return "no_prediction"
    p = r["pred"]
    g = max(r["gt"], key=lambda b: box_iou(p, b))
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])  # noqa: E731
    if area(p) > 4 * area(g):
        return "too_large"
    return "elsewhere" if box_iou(p, g) == 0 else "off_target"


def worst_table(rows, k=20):
    """The k worst images with their geometric failure type."""
    worst = sorted(rows, key=lambda r: r["iou"])[:k]
    return [dict(image=r["image"], iou=round(r["iou"], 3), failure=failure_type(r))
            for r in worst]


def output_table(rows):
    """Measurement table (spec 3.4): one row per image with the labelled objects, the
    candidates after the rules, the chosen box in ORIGINAL pixels, its area and aspect,
    the plate score and the final decision, plus the IoU."""
    out = []
    for r in rows:
        p = r["pred"]
        bo = None if p is None else tuple(round(v / r["scale"]) for v in p)
        out.append(dict(
            image=r["image"], n_objects=r.get("n_objects"), n_candidates=r.get("n_candidates"),
            decision="plate found" if p is not None else "no plate found",
            box_original_px=bo,
            box_area_px=None if bo is None else (bo[2] - bo[0]) * (bo[3] - bo[1]),
            box_aspect=None if p is None else round((p[2] - p[0]) / (p[3] - p[1]), 2),
            plate_score=None if r.get("score") is None else round(r["score"], 1),
            n_gt_plates=r["n_plates"], iou=round(r["iou"], 4)))
    return out


# ------------------------------------------------- stage-by-stage failure diagnosis
def masks_of(stages, cfg):
    """The cleaned masks of a multi-level config (thresholds x closings)."""
    return [_clean(b, cfg, wh) for b in _binaries(stages["edges"], cfg)
            for wh in _closings(cfg)]


def rule_failed(box, shape, cfg, extent):
    """Name of the first selection rule a box breaks, or '' if it passes them all."""
    w, h = box[2] - box[0], box[3] - box[1]
    frac = w * h / (shape[0] * shape[1])
    if frac < cfg["min_area_frac"]:
        return "area too small"
    if frac > cfg["max_area_frac"]:
        return "area too large"
    if w / h < cfg["aspect_min"]:
        return "aspect too low (tall/square/tilted)"
    if w / h > cfg["aspect_max"]:
        return "aspect too high"
    if extent < cfg["min_extent"]:
        return "extent too low"
    return ""


def diagnose_failure(gray, gt, cfg):
    """Where, in pipeline order, was the plate lost? (final pipeline, W13-T5)

    several_plates: > 1 GT plate (one box is returned); selection_error: a candidate
    matches the plate (IoU >= 0.5) but another scored higher; rejected_by_rules: an
    object matches the plate but breaks a rule (recorded); no_edges: < 10 % of the
    plate box is in the thresholded edge map; merged: the object containing the plate
    centre is > 2.5x the plate; fragmented: none of these.
    Returns (dict of measurements and the category, stage images).
    """
    box, st = run_config(gray, cfg, True)

    def match(b):  # best-matching plate, or the largest plate when nothing was found
        return box_iou(box, b) if box else (b[2] - b[0]) * (b[3] - b[1])

    g = max(gt, key=match)
    x1, y1, x2, y2 = g
    edge_cover = float((st["binary"][y1:y2, x1:x2] > 0).mean())
    gx = st["edges"].astype(float)
    crop = gray[y1:y2, x1:x2]
    d = dict(iou=image_iou(box, gt), n_plates=len(gt), plate_w=x2 - x1, plate_h=y2 - y1,
             plate_area_frac=(x2 - x1) * (y2 - y1) / gray.size,
             plate_aspect=(x2 - x1) / (y2 - y1), plate_std=float(crop.std()),
             gx_ratio=float(gx[y1:y2, x1:x2].mean() / max(gx.mean(), 1e-9)),
             edge_cover=edge_cover, pred=box, n_candidates=len(st["candidates"]))
    objs = []  # objects of every mask BEFORE the rules
    for m in masks_of(st, cfg):
        for c in mo.components(m):
            objs.append(((c["x"], c["y"], c["x"] + c["w"], c["y"] + c["h"]),
                         c["area"] / (c["w"] * c["h"])))
    best_obj = max(objs, key=lambda o: box_iou(o[0], g), default=None)
    best_obj_iou = box_iou(best_obj[0], g) if best_obj else 0.0
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    inside = [o for o in objs if o[0][0] <= cx < o[0][2] and o[0][1] <= cy < o[0][3]]
    biggest = max(inside, key=lambda o: (o[0][2] - o[0][0]) * (o[0][3] - o[0][1]),
                  default=None)
    cand_iou = max((box_iou(c, g) for c in st["candidates"]), default=0.0)
    d.update(best_object_iou=best_obj_iou, best_candidate_iou=cand_iou, rule_broken="")
    if len(gt) > 1:
        stage = "several_plates"
    elif cand_iou >= 0.5:
        stage = "selection_error"
    elif best_obj_iou >= 0.5:
        stage = "rejected_by_rules"
        d["rule_broken"] = rule_failed(best_obj[0], gray.shape, cfg, best_obj[1])
    elif edge_cover < 0.10:
        stage = "no_edges"
    elif biggest is not None and (biggest[0][2] - biggest[0][0]) * (
            biggest[0][3] - biggest[0][1]) > 2.5 * (x2 - x1) * (y2 - y1):
        stage = "merged"
    else:
        stage = "fragmented"
    d["stage_category"] = stage
    d["size_class"] = ("small (h < 12 px)" if y2 - y1 < 12 else
                       "close-up (> 10 % of image)" if d["plate_area_frac"] > .10 else
                       "normal")
    return d, st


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
    summaries = []
    for label, path in todo:
        rows = evaluate(load_config(path), a.split)
        write_rows(rows, out, label)
        s = summarize_full(rows)
        summaries.append(dict(pipeline=label, **s))
        log_run(author="M4", pipeline=label, stage="full", method=label,
                params=str(path), seed=0, split=a.split, n_images=s["n"],
                time_s=round(s["time_s"], 2), mean_iou=round(s["mean_iou"], 4),
                det_rate=round(s["det_rate"], 4), notes=f"evaluation on {a.split}")
        print(f"{label:16s} n={s['n']} mean IoU={s['mean_iou']:.3f} "
              f"std={s['std_iou']:.3f} best={s['best']:.2f} worst={s['worst']:.2f} "
              f"det={100 * s['det_rate']:.1f}% | {s['n_unique']} photos: "
              f"{s['unique_mean_iou']:.3f} | plates {s['plates_found']}/{s['n_plates']} "
              f"| {s['ms_per_image']:.1f} ms/img")
    import pandas as pd
    pd.DataFrame(summaries).to_csv(out.with_name(out.stem.replace("per_image", "summary")
                                                 + ".csv"), index=False)
    if a.all:  # failure types of EVERY pipeline + measurement table of the final one
        pi = pd.read_csv(out)
        pi["failure"] = [failure_type(dict(iou=r.iou, pred=eval(r.pred_box),
                                           gt=eval(r.gt_boxes))) for r in pi.itertuples()]
        pi.groupby("pipeline", sort=False).failure.value_counts().unstack(fill_value=0).to_csv(
            out.with_name(out.stem.replace("per_image", "failures_by_pipeline") + ".csv"))
    pd.DataFrame(output_table(rows)).to_csv(
        out.with_name(out.stem.replace("per_image", "output_table") + ".csv"), index=False)
    stage = pd.DataFrame([r["stage_ms"] for r in rows])
    stage.agg(["mean", "median", "max"]).T.to_csv(out.with_name(
        out.stem.replace("per_image", "stage_ms") + ".csv"))
    if a.split == "test":
        print("Failure candidates (last pipeline):")
        for r in worst_table(rows):
            print(r)


if __name__ == "__main__":
    main()
