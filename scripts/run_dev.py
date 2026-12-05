"""Run any config on the dev set and append a row to experiments/log.csv.

Example: python -m scripts.run_dev --config configs/pipeline_c.yaml --author M2 \
    --stage smoothing --method gaussian --params k=5
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluate import evaluate, load_config, summarize  # noqa: E402
from src.experiment_log import log_run  # noqa: E402


def main():
    """CLI. Refuses the test split: only src.evaluate may touch it."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--author", required=True)
    ap.add_argument("--pipeline", default="")
    ap.add_argument("--stage", default="full")
    ap.add_argument("--method", default="")
    ap.add_argument("--params", default="")
    ap.add_argument("--notes", default="")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--data-root", default=None, help="e.g. data/variants/blur_3.0")
    a = ap.parse_args()
    cfg = load_config(a.config)
    kw = {"data_root": a.data_root} if a.data_root else {}
    rows = evaluate(cfg, "dev", limit=a.limit, **kw)
    s = summarize(rows)
    log_run(author=a.author, pipeline=a.pipeline or os.path.basename(a.config),
            stage=a.stage, method=a.method, params=a.params, seed=0, split="dev",
            n_images=s["n"], time_s=round(s["time_s"], 2),
            mean_iou=round(s["mean_iou"], 4), det_rate=round(s["det_rate"], 4),
            notes=a.notes)
    print(s)


if __name__ == "__main__":
    main()
