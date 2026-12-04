"""Append one row per run to experiments/log.csv (create it if needed)."""
import csv
import datetime
from pathlib import Path

LOG = Path(__file__).resolve().parents[1] / "experiments" / "log.csv"
FIELDS = ["run_id", "date", "author", "pipeline", "stage", "method", "params",
          "seed", "split", "n_images", "time_s", "mean_iou", "det_rate", "psnr",
          "notes"]


def log_run(**row):
    """Example: log_run(author="M2", pipeline="C", stage="smoothing",
    method="gaussian", params="k=5", seed=0, split="dev", n_images=303,
    time_s=41.2, mean_iou=0.61, det_rate=0.68)."""
    LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG.exists()
    n = 1 if new else sum(1 for _ in LOG.open())
    with LOG.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        row.setdefault("run_id", f"R{n:04d}")
        row.setdefault("date", datetime.date.today().isoformat())
        w.writerow({k: row.get(k, "") for k in FIELDS})
