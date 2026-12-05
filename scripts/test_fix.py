"""W13-T5: the concrete fix for the most common failure ('rejected_by_rules': the plate
became an object but an area / aspect / extent rule removed it), tested on DEV ONLY.
The frozen final.yaml is NOT changed. Result: no variant gains more than +0.002 mean
IoU / +1 point detection on dev, so none is adopted (notebooks/02_results.ipynb, sec. 6).

Fix 1: widen the shape rules from the 5th-95th to the 1st-99th percentile of the dev
plates (experiments/w10_gt_percentiles_dev.csv). Fix 2: measure the extent rule on the
object with its holes filled (a plate often becomes a ring). Fix 3: multiply the plate
score by Otsu's separability eta (plates have two clean gray levels, texture does not).
All three only touch the selection stage (owner M4).
Output: experiments/w13_fix_dev.csv, experiments/dev_failures_fix.csv.
Usage: python -m scripts.test_fix
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.failure_analysis import main as diagnose  # noqa: E402
from scripts.run_ablations import run  # noqa: E402
from scripts.run_studies import OUT, dev_images  # noqa: E402
from src.evaluate import ROOT, load_config  # noqa: E402
from src.experiment_log import log_run  # noqa: E402

FINAL = load_config(ROOT / "configs" / "final.yaml")
PCT = pd.read_csv(ROOT / "experiments" / "w10_gt_percentiles_dev.csv", index_col=0)
P99 = dict(min_area_frac=round(PCT.loc["area_frac", "0.01"], 4),
           max_area_frac=round(PCT.loc["area_frac", "0.99"], 4),
           aspect_min=round(PCT.loc["aspect", "0.01"], 2),
           aspect_max=round(PCT.loc["aspect", "0.99"], 2))
VARIANTS = [("final (5th-95th pct rules)", {}),
            ("fix 1: 1st-99th pct area + aspect", P99),
            ("fix 1 + extent >= 0.35", {**P99, "min_extent": 0.35}),
            ("fix 2: extent of the hole-filled object", {"extent_filled": True}),
            ("fix 1 + fix 2", {**P99, "extent_filled": True}),
            ("fix 3: score x Otsu separability eta", {"score": "trans_contrast_eta"}),
            ("fix 1 + fix 3", {**P99, "score": "trans_contrast_eta"}),
            ("fix 1 + fix 2 + fix 3", {**P99, "extent_filled": True,
                                       "score": "trans_contrast_eta"})]
CHOSEN = {**P99, "score": "trans_contrast_eta"}  # best dev variant (diagnosed below)


def main():
    rows = []
    for label, change in VARIANTS:
        m, d, sec = run({**FINAL, **change})
        rows.append(dict(variant=label, params=change, mean_iou=m, det_rate=d))
        log_run(author="M4", pipeline="final", stage="selection", method=label,
                params=", ".join(f"{k}={v}" for k, v in change.items()) or "final.yaml",
                seed=0, split="dev", n_images=len(dev_images()), time_s=round(sec, 2),
                mean_iou=round(m, 4), det_rate=round(d, 4),
                notes="failure fix tested on dev (W13-T5)")
        print(f"{label:36s} IoU={m:.3f} det={100 * d:.1f}%")
    pd.DataFrame(rows).to_csv(OUT / "w13_fix_dev.csv", index=False)
    diagnose("dev", CHOSEN, tag="_fix")


if __name__ == "__main__":
    main()
