# Data

**Dataset:** Car License Plate Detection (makeml), published on Kaggle as
[`andrewmvd/car-plate-detection`](https://www.kaggle.com/datasets/andrewmvd/car-plate-detection)
and mirrored by Dataset Ninja ("Car License Plate", Supervisely format).
**Licence:** CC0 1.0 (public domain), stated in `raw/LICENSE.md` of the download; cited in
the report anyway.

Raw images are **not** committed (`.gitignore`). Download them into `data/raw/`:

```
pip install dataset-tools          # then:
python data/download.py            # Dataset Ninja copy (the one all results use)
# or: pip install kagglehub && python data/download_kaggle.py   (Kaggle copy, VOC XML;
#     needs KAGGLE_USERNAME / KAGGLE_KEY)
```

Layout after download (Dataset Ninja): `raw/ds/img/Cars0.png … Cars432.png` and
`raw/ds/ann/Cars0.png.json …` (one rectangle per plate, class "license plate").
`src/data.find_dataset` also accepts the Kaggle layout (`images/`, `annotations/*.xml`).

`splits/` holds the fixed split (made once by `python -m scripts.make_split`, seed 42,
never changed): `dev.txt` (303 images), `test.txt` (130 images) and
`duplicate_groups.txt` (86 photos that appear 2-5 times; copies are kept on one side).

## Dataset criteria check (spec Section 1, counted by us)

| Criterion | Requirement | Our dataset (counted) |
|---|---|---|
| Size | ≥ 100 real images | **433** real photos (297 distinct photos; notebook 01, 2A) |
| Ground truth | a reference for every test image | **433** annotation files for 433 images, **471** plate boxes; 0 images without a plate; automatic checks found 0 issues (notebook 01, 2B) |
| Task difficulty | output = measurement/decision; needs separating objects from background | output = plate box or "no plate found"; the plate must be separated from the car body, grille, text and scene (baselines that threshold the image score IoU 0.08 on test) |
| Real-world mess | ≥ 2 of: low contrast, uneven illumination, noise, blur, gaps/touching after thresholding | uneven illumination (Otsu threshold 86-145 across images), low contrast (green plates, dusk), blur in a few photos, and after thresholding the characters are **separate strokes (gaps)** that **touch** the bumper and grille (notebook 01 1D-1F, notebook 03 Fig. 2) |
| Not a toy | no built-in/synthetic main dataset; not one threshold/filter | real web photos; needs edges + threshold + morphology + shape selection (ablation A5: 0.034 without morphology) |
| Licence | academic use allowed; cite the source | CC0 1.0; cited in README and report |
| Feasibility | whole test set < 10 min on free Colab CPU | **1.2 s** for the 130 test images (9 ms per image, `experiments/test_stage_ms.csv`) |

## Notes found during the image analysis (notebook 01)
* 315 files are 16-bit RGBA, 110 are 8-bit RGB, 8 are 8-bit RGBA; three cut-out cars have a
  transparent background. The loader keeps the top 8 bits and composites RGBA onto white.
* Copies of a photo were annotated independently: two annotations of the same plate agree
  only to a mean IoU of 0.80.
* Some cars carry a model-name plate ("KWID", "Ciaz") that is labelled as a plate.
* No pixel-level masks exist; the ground truth is boxes, so the metric is box IoU.
