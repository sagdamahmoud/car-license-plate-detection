"""W13-T2: compare the candidate final pipelines on the DEV set only.

Candidates: the reference C, the ablation variants that tied it, and C + a median 3x3
pre-filter (A2 suggested it for noisy inputs). Each is run on the clean dev images and
on dev images degraded with the middle level of every noise model (seed 0).
Output: experiments/w13_final_candidates.csv (+ log rows, notes 'final-choice').

Selection rule (decided before looking at the table): highest clean-dev mean IoU; if
several are within 0.005, the one with the fewest stages, then the fastest.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data  # noqa: E402
from src.experiment_log import log_run  # noqa: E402
from scripts.run_ablations import run  # noqa: E402
from scripts.run_studies import NOISE, OUT, REF, dev_images  # noqa: E402

CANDIDATES = [
    ("C reference", {}, 0),
    ("C + median 3x3 pre-filter", {"prefilter": "median"}, 1),
    ("C + Hough line removal 0.6H", {"remove_lines": 0.6}, 1),
    ("C + row linking 8 px", {"link_gap": 8}, 1),
    ("C with frequency Butterworth D0=20%", {"smooth": "frequency",
                                             "freq_kind": "butterworth", "d0_frac": 0.2}, 0),
]


def main():
    rows = []
    for label, change, extra_stages in CANDIDATES:
        cfg = {**REF, **change}
        m, d, sec = run(cfg)
        r = dict(candidate=label, extra_stages=extra_stages, clean_iou=m, clean_det=d,
                 ms_per_image=1000 * sec / len(dev_images()))
        for kind in ("gaussian", "salt_pepper", "speckle", "poisson"):
            lvl = NOISE[kind][1]
            r[f"{kind}_{lvl}"] = run(cfg, lambda g, k=kind, v=lvl: data.degrade(g, k, v, 0))[0]
        rows.append(r)
        log_run(author="M1", pipeline="C", stage="final-choice", method=label,
                params=", ".join(f"{k}={v}" for k, v in change.items()) or "reference",
                seed=0, split="dev", n_images=len(dev_images()), time_s=round(sec, 2),
                mean_iou=round(m, 4), det_rate=round(d, 4),
                notes="final-choice (noisy columns in w13_final_candidates.csv)")
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    df = pd.DataFrame(rows)
    df["noisy_mean"] = df[[c for c in df.columns if c.split("_")[0] in
                           ("gaussian", "salt", "speckle", "poisson")]].mean(axis=1)
    df.to_csv(OUT / "w13_final_candidates.csv", index=False)


if __name__ == "__main__":
    main()
