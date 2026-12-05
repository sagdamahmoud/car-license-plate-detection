# License plate localization (CSE281, classical image processing)

Input: one car photo. Output: plate box (x1, y1, x2, y2) in original pixels, or
"no plate found". Primary metric: box IoU with the best-matching plate (mean over the
test images, a miss scores 0); secondary: detection rate (IoU >= 0.5). No machine
learning, no ready-made detector. Dataset: Car License Plate Detection, makeml / Kaggle
`andrewmvd/car-plate-detection` (CC0), downloaded from Dataset Ninja (Supervisely format).

## Results (test set, evaluated once after freezing `configs/final.yaml`)
| Pipeline | Test mean IoU (std) | Found (IoU >= 0.5) | 97 unique photos | Plates found / 148 | Dev mean IoU |
|---|---|---|---|---|---|
| Baseline 1: threshold 127 + largest object | 0.076 (0.186) | 5.4 % | 0.068 | 7 | 0.060 |
| Baseline 2: Otsu + 3x3 opening + largest object | 0.081 (0.187) | 5.4 % | 0.069 | 7 | 0.048 |
| Pipeline A: Sobel magnitude + fixed threshold | 0.119 (0.257) | 12.3 % | 0.132 | 16 | 0.140 |
| Pipeline B: + Gaussian, Sobel-x, Otsu, row linking | 0.105 (0.245) | 10.8 % | 0.115 | 14 | 0.161 |
| **Final = Pipeline C** | **0.308 (0.336)** | **33.8 %** | 0.267 | **44** | 0.394 |

Robustness (test, 3 seeds): 68-80 % of the clean IoU at the strongest level of each of
four noise models (0.208-0.247). Speed: 9 ms per image; the 130 test images take 1.2 s.
Full tables: `notebooks/02_results.ipynb`; report: `report/report.pdf`; slides: `report/slides.pdf`.

## Final pipeline (`configs/final.yaml`, frozen)
gray at W = 400 -> Gaussian 5x5 -> |Sobel-x| scaled by its 99.5th percentile -> Otsu t,
binaries at t, 1.5t, 2t -> closings 9x3, 17x3, 31x5 + opening 3x3 (9 masks) -> objects
passing area 0.23-14.6 %, aspect 1.39-5.0, extent >= 0.45 -> highest
(character transitions x gray std) wins. Block diagram: `report/figures/block_C.png`.

## Team
| Member | Name | GitHub | Package | Files |
|---|---|---|---|---|
| M1 | Habiba Ahmed | [habibaaaahmed](https://github.com/habibaaaahmed) | Tech lead + data/baselines/pipelines | data.py, metrics.py, pipeline.py, evaluate.py |
| M2 | Saja Ayman | [sajaaymaan](https://github.com/sajaaymaan) | Enhancement + restoration | enhancement.py, restoration.py |
| M3 | Sagda Mahmoud | [sagdamahmoud](https://github.com/sagdamahmoud) | Frequency + segmentation | frequency.py, segmentation.py |
| M4 | Haneen Ehab | [haneenehabb](https://github.com/haneenehabb) | Morphology + selection, failures, demo | morphology.py, run_pipeline.py, app/ |

## Reproduce
```
git clone https://github.com/sagdamahmoud/car-license-plate-detection
cd car-license-plate-detection
pip install -r requirements.txt
python data/download.py                          # fetch images (not committed)
pytest -q                                        # unit tests incl. 15 hand-worked examples
python -m scripts.make_split                     # done ONCE: group-aware split, seed 42
python -m scripts.run_dev --config configs/baseline_trivial.yaml --author M1   # any config on dev, logged
python -m scripts.run_studies --study all        # Week 11-12 parameter studies (dev)
python -m scripts.verify_numpy                   # NumPy vs OpenCV / skimage / SciPy table
python -m scripts.draw_block_diagrams            # report/figures/block_*.png
python -m scripts.run_ablations                  # Week 13 ablations A1-A9 (dev)
python -m scripts.choose_final                   # candidate table for the final choice (dev)
python -m src.evaluate --split test --all        # THE command for the test metrics (needs frozen final.yaml)
python -m scripts.run_robustness                 # 4 noise models x 3 levels x 3 seeds (test)
python -m scripts.eval_restoration_test          # restoration MSE / PSNR per test image
python -m scripts.failure_analysis               # stage-by-stage diagnosis of test failures
python -m scripts.test_fix                       # proposed fixes, dev only
python -m src.run_pipeline some_car.png          # single image -> output.png + decision
python -m app.app                                # Gradio demo (add --share in Colab)
cd report && latexmk -pdf report.tex             # report (uses IEEEtran when installed, e.g. Overleaf)
```
Notebooks (import from `src/`): `00_colab_setup` (fresh Colab: clone, install, download,
test, demo), `01_image_analysis` (Week 10), `03_stage_studies` (Weeks 11-12 studies),
`02_results` (Week 13, final results; reads the CSV files, computes nothing new).
Every run is a row of `experiments/log.csv` (323 rows: 281 dev, 42 test). Re-running the
test command appends reproduction rows to the log. CI (`.github/workflows/tests.yml`)
runs flake8 and the unit tests on every push and pull request; they need no dataset.

## Repository
```
README.md  requirements.txt (pinned)  .github/workflows/tests.yml (CI: flake8 + pytest)
configs/       baseline_*.yaml, pipeline_{a,b,c}.yaml, final.yaml (frozen), noise.yaml
data/          download.py, download_kaggle.py, README.md (criteria check), splits/
notebooks/     00_colab_setup, 01_image_analysis, 02_results, 03_stage_studies
src/           data, metrics, enhancement, restoration, frequency, segmentation,
               morphology, pipeline, evaluate, run_pipeline, experiment_log
scripts/       one command per study / ablation / evaluation step (see Reproduce)
tests/         unit tests incl. hand-worked examples (no dataset needed)
experiments/   log.csv, per-study and per-image CSV files, figures/
app/app.py     Gradio demo
report/        report.tex/.pdf, slides.pptx/.pdf, figures/, notes/ (problem, borders,
               hand examples, decisions, compliance, defense, weekly notes)
```

## Data
Download and criteria check: `data/README.md`. 433 images (CC0) = 297 unique photos: 86 photos appear 2-5 times, each annotated
separately. The split is group-aware (copies never cross dev/test): 303 dev / 130 test,
seed 42, files in `data/splits/`. Working width W = 400 px (median width); RGBA files are
composited onto white and 16-bit files keep their top 8 bits (`src/data.py`).
