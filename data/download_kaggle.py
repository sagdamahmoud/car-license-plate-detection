"""data/download_kaggle.py: download the Kaggle dataset into data/raw/ (not committed).

Source: kaggle.com/datasets/andrewmvd/car-plate-detection (CC0, makeml).
Needs KAGGLE_USERNAME and KAGGLE_KEY in the environment (Colab Secrets).
Run:  python data/download_kaggle.py
"""
import shutil
from pathlib import Path

import kagglehub

DEST = Path(__file__).resolve().parent / "raw"

if __name__ == "__main__":
    src = Path(kagglehub.dataset_download("andrewmvd/car-plate-detection"))
    if not DEST.exists():
        shutil.copytree(src, DEST)
    print("images:", len(list(DEST.rglob("*.png"))),
          "xml:", len(list(DEST.rglob("*.xml"))))
