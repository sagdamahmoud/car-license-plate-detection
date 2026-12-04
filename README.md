# License plate localization (CSE281, classical image processing)

Input: one car photo. Output: plate box (x1, y1, x2, y2) in original pixels, or
"no plate found". Primary metric: box IoU with the best-matching plate (mean over the
test images, a miss scores 0); secondary: detection rate (IoU >= 0.5). No machine
learning, no ready-made detector. Dataset: Car License Plate Detection, makeml / Kaggle
`andrewmvd/car-plate-detection` (CC0, 433 images, 471 plate boxes).

Problem statement and metric: `report/notes/problem.md`.
Dataset criteria check: `data/README.md`.

## Team
| Member | Name | GitHub | Package | Files |
|---|---|---|---|---|
| M1 | Habiba Ahmed | | Tech lead + data/baselines/pipelines | data.py, metrics.py, pipeline.py, evaluate.py |
| M2 | Saja Ayman | | Enhancement + restoration | enhancement.py, restoration.py |
| M3 | Sagda Mahmoud | | Frequency + segmentation | frequency.py, segmentation.py |
| M4 | Haneen Ehab | | Morphology + selection, failures, demo | morphology.py, run_pipeline.py, app/ |

## Setup
```
pip install -r requirements.txt
python data/download.py          # fetch images (not committed)
```
Colab: `notebooks/00_colab_setup.ipynb`.

## Plan
Week 10 baselines ready, Week 12 stages working, Week 13 results frozen, Week 14 final
discussion. Results table and run commands are added as the work lands.
