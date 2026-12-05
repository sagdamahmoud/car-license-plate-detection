"""W13-T4: the FROZEN final pipeline at 3 noise levels x 3 seeds, for each of the four
noise models of configs/noise.yaml, on the test images (it measures, it does not tune).

Output: experiments/robustness.csv (one row per model and level: mean +- std of the
mean IoU over the seeds, detection rate, PSNR of the noisy input) and
experiments/robustness_runs.csv (one row per seed). Usage: python -m scripts.run_robustness
"""
import os
import sys
from functools import partial

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data, metrics  # noqa: E402
from src.evaluate import ROOT, SPLITS, DATA, evaluate, load_config, summarize  # noqa: E402
from src.experiment_log import log_run  # noqa: E402

KINDS = ("gaussian", "salt_pepper", "speckle", "poisson")


def input_psnr(kind, level, seed, width):
    """Mean PSNR of the degraded test images against the clean ones."""
    img_dir, _ = data.find_dataset(DATA)
    vals = []
    for n in data.read_split(SPLITS, "test"):
        g = data.load_image(data.image_path(img_dir, n), width)[0]
        vals.append(metrics.psnr(g, data.degrade(g, kind, level, seed)))
    return float(np.mean(vals))


def main():
    cfg = load_config(ROOT / "configs" / "final.yaml")
    if not cfg.get("frozen"):
        raise SystemExit("Freeze configs/final.yaml first.")
    noise = load_config(ROOT / "configs" / "noise.yaml")
    clean = summarize(evaluate(cfg, "test"))
    runs = [dict(kind="clean", level=0, seed="-", mean_iou=clean["mean_iou"],
                 det_rate=clean["det_rate"], input_psnr=np.inf)]
    for kind in KINDS:
        for level in noise[kind]:
            for s in noise["seeds"]:
                r = summarize(evaluate(cfg, "test", transform=partial(
                    data.degrade, kind=kind, level=level, seed=s)))
                runs.append(dict(kind=kind, level=level, seed=s, mean_iou=r["mean_iou"],
                                 det_rate=r["det_rate"],
                                 input_psnr=input_psnr(kind, level, s, cfg["width"])))
                log_run(author="M1", pipeline="final", stage="robustness", method=kind,
                        params=f"level={level}", seed=s, split="test", n_images=r["n"],
                        time_s=round(r["time_s"], 2), mean_iou=round(r["mean_iou"], 4),
                        det_rate=round(r["det_rate"], 4),
                        psnr=round(runs[-1]["input_psnr"], 3),
                        notes="robustness of the frozen final pipeline (W13-T4)")
            last = runs[-3:]
            print(f"{kind:12s} {level:6}: IoU {np.mean([x['mean_iou'] for x in last]):.3f}"
                  f" +- {np.std([x['mean_iou'] for x in last]):.3f}")
    df = pd.DataFrame(runs)
    df.to_csv(ROOT / "experiments" / "robustness_runs.csv", index=False)
    agg = df.groupby(["kind", "level"], sort=False).agg(
        mean_iou=("mean_iou", "mean"), std_iou_over_seeds=("mean_iou", "std"),
        det_rate=("det_rate", "mean"), input_psnr=("input_psnr", "mean")).reset_index()
    agg["std_iou_over_seeds"] = df.groupby(["kind", "level"], sort=False).mean_iou.std(
        ddof=0).values
    agg.to_csv(ROOT / "experiments" / "robustness.csv", index=False)
    print(agg.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
