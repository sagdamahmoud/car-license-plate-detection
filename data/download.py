"""data/download.py: download the dataset into data/raw/ (not committed).

Source: Dataset Ninja 'Car License Plate' (Supervisely format), a mirror of the
Kaggle / makeml dataset. Run:  python data/download.py
"""
from pathlib import Path

import dataset_tools as dtools

DEST = Path(__file__).resolve().parent / "raw"

if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    dtools.download(dataset="Car License Plate", dst_dir=str(DEST))
    print("images:", len([p for p in DEST.rglob("*") if p.suffix.lower() in
                          (".png", ".jpg", ".jpeg") and p.parent.name in ("img", "images")]),
          "annotations:", len([p for p in DEST.rglob("*.json") if p.parent.name == "ann"]))
