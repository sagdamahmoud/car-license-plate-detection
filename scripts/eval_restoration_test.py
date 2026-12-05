"""Spec 3.6 (restoration): MSE and PSNR per TEST image against the clean reference,
for the restoration filters chosen on dev (A2: median 3x3 for salt-and-pepper p=0.05;
A9: Wiener K=0.01 for 9-px motion blur + noise sigma 2), compared with the unprocessed
(degraded) input. Seed 0. Output: experiments/test_restoration_per_image.csv
Usage: python -m scripts.eval_restoration_test
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data, metrics  # noqa: E402
from src import restoration as rest  # noqa: E402
from src.evaluate import DATA, ROOT, SPLITS  # noqa: E402


def degrade_blur(g, seed=0):
    rng = np.random.default_rng(seed)
    b = rest.blur(g, rest.motion_psf(9)) + rng.normal(0, 2, g.shape)
    return np.round(np.clip(b, 0, 255)).astype(np.uint8)


CASES = {
    "salt_pepper 0.05 -> median 3x3": (lambda g: data.degrade(g, "salt_pepper", 0.05, 0),
                                       lambda n: rest.median_filter(n, 3)),
    "salt_pepper 0.05 -> mean 3x3": (lambda g: data.degrade(g, "salt_pepper", 0.05, 0),
                                     lambda n: rest.arithmetic_mean(n, 3)),
    "motion blur 9 px -> Wiener K=0.01": (degrade_blur,
                                          lambda n: rest.wiener_filter(n, rest.motion_psf(9),
                                                                       0.01)),
}


def main():
    img_dir, _ = data.find_dataset(DATA)
    rows = []
    for name in data.read_split(SPLITS, "test"):
        g = data.load_image(data.image_path(img_dir, name), 400)[0]
        for case, (deg, fix) in CASES.items():
            n = deg(g)
            o = fix(n)
            rows.append(dict(image=name, case=case, mse_input=metrics.mse(g, n),
                             psnr_input=metrics.psnr(g, n), mse_output=metrics.mse(g, o),
                             psnr_output=metrics.psnr(g, o)))
    df = pd.DataFrame(rows)
    df["psnr_gain"] = df.psnr_output - df.psnr_input
    df.to_csv(ROOT / "experiments" / "test_restoration_per_image.csv", index=False)
    s = df.groupby("case").agg(psnr_input=("psnr_input", "mean"),
                               psnr_output=("psnr_output", "mean"),
                               gain_mean=("psnr_gain", "mean"), gain_std=("psnr_gain", "std"),
                               improved=("psnr_gain", lambda x: (x > 0).mean()),
                               mse_input=("mse_input", "mean"),
                               mse_output=("mse_output", "mean"))
    s.to_csv(ROOT / "experiments" / "test_restoration_summary.csv")
    print(s.round(2).to_string())


if __name__ == "__main__":
    main()
