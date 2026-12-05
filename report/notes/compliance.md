# Compliance check against the specification (playbook Part 11, final review)

> Team: M1 = Habiba Ahmed, M2 = Saja Ayman, M3 = Sagda Mahmoud, M4 = Haneen Ehab.

✅ = done, with the evidence in the repository. 👥 = can only be done by the team (GitHub
accounts, names, presentation); nothing in the repository blocks it.
Notebooks: NB01 = `notebooks/01_image_analysis`, NB03 = `03_stage_studies`,
NB02 = `02_results`; report = `report/report.pdf`.

| § | Requirement | Status | Evidence |
|---|---|---|---|
| 1 | ≥ 100 images or 20 with masks | ✅ | 433 real photos (`data/README.md` criteria table) |
| 1 | Ground truth for every test image | ✅ | 433 annotation files, 471 boxes, 0 issues (NB01 2B) |
| 1 | Output is a measurement/decision; separating objects from background | ✅ | box or "no plate found" (`report/notes/problem.md`) |
| 1 | ≥ 2 kinds of real-world mess | ✅ | uneven light, low contrast, blur, gaps/touching after threshold (`data/README.md`, NB01 1D–1F) |
| 1 | Not a toy; not one threshold or filter | ✅ | A5: 0.034 without morphology; baselines 0.08 |
| 1 | Licence permits academic use; cite source | ✅ | CC0 1.0, cited in README, data README, report [8] |
| 1 | Test set < 10 min on free Colab CPU | ✅ | 1.2 s for 130 images (`experiments/test_stage_ms.csv`, report, timing table) |
| 1 | Classical IP only, no ML; Python + NumPy/OpenCV/skimage/SciPy/Matplotlib | ✅ | `requirements.txt`; the plate score is a hand-designed measurement |
| 3.1 | Problem paragraph: user, output, cost | ✅ | `report/notes/problem.md`, report §I |
| 3.1 | Input, output, primary metric justified by error costs | ✅ | same; IoU + detection rate |
| 3.1 | EDA: size, dtype, range, histograms typical/difficult, noise, illumination | ✅ | NB01 1A–1F |
| 3.1 | Centred log-magnitude spectra of samples | ✅ | NB01 1G (Fig. 7, 8) |
| 3.1 | Resolution and gray-level reduction, lowest usable setting | ✅ | NB01 1H: ≈ 200 px wide and 8 levels |
| 3.1 | Findings list with a design decision each | ✅ | NB01 section 4 (13 rows); report, findings table |
| 3.2 | Dev/test split, tuning on dev, test once | ✅ | `data/splits/`, group-aware; frozen-config guard in `src/evaluate.py` |
| 3.2 | Ground truth; second-member check if self-labelled | ✅ | GT comes with the dataset (not self-labelled); automatic checks + copy agreement 0.80; optional sheet `experiments/w10_gt_check_sheet.csv` |
| 3.2 | One consistent loading function | ✅ | `src/data.load_image` (BGR→RGB/gray, 16→8 bit, RGBA→white, resize) |
| 3.2 | Controlled degradation (Gaussian, S&P, speckle, Poisson), fixed seed | ✅ | `src/data.degrade`, `configs/noise.yaml`, test of same seed |
| 3.2 | Metrics MSE, PSNR, IoU tested on hand-worked arrays | ✅ | `src/metrics.py`, `tests/test_metrics.py`, NB01 2E |
| 3.3 | Trivial (127) and simple (Otsu + 3×3 opening) baselines | ✅ | `configs/baseline_*.yaml`, log R0001–R0002, report, test-results table |
| 3.4 | Three pipelines of increasing sophistication (detection track) | ✅ | `configs/pipeline_{a,b,c}.yaml`, NB03 §1 |
| 3.4 | Spatial enhancement compared (negative, log, gamma, stretching, equalization; mean/Gaussian/median; Laplacian and gradient sharpening), histograms before/after, defect corrected | ✅ | NB03 §5–6 (Fig. 5, Finding 5 table), `w12_enhancement.csv`, `w12_sharpening.csv` |
| 3.4 | Restoration: mean-type + order-statistic vs ≥ 2 noise models; MSE/PSNR per type, level, filter | ✅ | 4 models × 3 levels × 10 filters, `w12_restoration.csv`, NB03 §7 |
| 3.4 | Frequency: DFT, spectrum, IDFT; ideal/Butterworth/Gaussian; D0; blurring, ringing; vs spatial | ✅ | NB03 §8, `w12_frequency*.csv`, `scripts/verify_numpy.py` |
| 3.4 | Segmentation: Roberts, Prewitt, Sobel, Laplacian, LoG; global/Otsu/adaptive; linking/Hough | ✅ | `w12_detectors.csv`, `w12_thresholds.csv`, B's row linking, A7 Hough, A8 |
| 3.4 | Morphology: erosion, dilation, opening, closing, SE shape/size, hole filling, small objects, connecting broken objects | ✅ | `w12_se_*.csv`, `w12_morph_steps.csv`, A5, A6 |
| 3.4 | Measurement: labelling, count, area, box, decision rule; table per test image | ✅ | `experiments/test_output_table.csv` (`src/evaluate.output_table`), NB02 §3 |
| 3.4 | Block diagram with dtype/range for every pipeline | ✅ | `report/figures/block_{baselines,A,B,C}.png` |
| 3.4 | ≥ 2 NumPy implementations per package, checked vs library | ✅ | 22 functions, `experiments/w12_numpy_vs_library.csv` |
| 3.4 | Hand-worked 3×3/5×5 example for every NumPy implementation | ✅ | `report/notes/hand_examples.md` (15), `tests/test_hand_examples.py` |
| 3.4 | Justify kernel, cutoff, order, threshold, SE, order of operations | ✅ | report §III-B "Why each stage", NB03 findings, A6 |
| 3.4 | Border handling stated, identical in NumPy and library | ✅ | `report/notes/borders.md` |
| 3.4 | Smoothing filter chosen from evidence per noise type | ✅ | `w12_smoothing_psnr.csv`, NB03 §6 |
| 3.4 | Spectrum before/after filtering, structures removed | ✅ | NB03 Fig. 8; report, spectrum before/after figure |
| 3.4 | Recommended extras: histogram matching, inverse/Wiener, boundary extraction | ✅ (2 of 3) | A9 inverse/Wiener; `morphology.boundary` in the demo; histogram matching not done |
| 3.5 | One experiment CSV with all required columns | ✅ | `experiments/log.csv` (323 rows) |
| 3.5 | One factor at a time: kernel (3), D0 (3), threshold (3), SE size (3), shape (2) | ✅ | report, one-factor studies table |
| 3.5 | ≥ 4 ablations | ✅ | 9 (A1–A9), `w13_A*.csv`, NB02 §1 |
| 3.5 | Intermediate images interpreted (over-smoothing, lost detail, merged objects) | ✅ | NB03 Fig. 2, 9; NB02 Fig. A1, A5, A6; failure figures |
| 3.5 | Final pipeline at 3 noise levels × 3 seeds, mean ± std | ✅ | `experiments/robustness.csv` (4 noise models) |
| 3.6 | Test: IoU per image, mean, std, best, worst | ✅ | `experiments/test_per_image.csv`, `test_summary.csv` |
| 3.6 | Restoration: MSE/PSNR per image vs unprocessed input, side by side | ✅ | `experiments/test_restoration_*.csv`, NB02 Fig. 5 |
| 3.6 | Failure analysis: ≥ 20 worst, categories, intermediate images, reasons | ✅ | all 86 diagnosed, 36 inspected; `test_failures*.csv`, `figures/w13/failures_*.png`; every pipeline: `test_failures_by_pipeline.csv` |
| 3.6 | Most common failure, causing stage, one concrete fix (tested) | ✅ | rules rejection; 3 fixes tested on dev (`w13_fix_dev.csv`), v1.1 proposal |
| 3.7 | Final configuration in one file | ✅ | `configs/final.yaml` (frozen) |
| 3.7 | Single entry point | ✅ | `python -m src.run_pipeline image.png` |
| 3.7 | Live demo | ✅ | `app/app.py` (Gradio), screenshots `figures/w13/demo_*.png` |
| 3.7 | Time per image and per stage | ✅ | `experiments/test_stage_ms.csv`, demo timing table |
| 4 | Each member: a package, ≥ 2 NumPy impl., ≥ 1 experiment | ✅ | report, contributions table |
| 4 | Own GitHub account, branches, PRs reviewed by another member | 👥 | commit plan in `report/notes/week10.md`, `week12.md`, `week13.md` |
| 4 | Everyone writes own report section and presents | 👥 | section owners: playbook Part 9.1; slide owners on each slide |
| 4 | Everyone can explain the whole pipeline | 👥 | `report/notes/defense.md` |
| 4 | Contribution table in the report | ✅ | report, contributions table (names to fill in) |
| 4 | Team size 5 to 6 | 👥 | team decision (not handled in the repository) |
| 5 | Checkpoints Weeks 9, 10, 12, 13, final Week 14 | ✅ | NB01 (W10), NB03 (W12), NB02 (W13); weekly notes |
| 6.1 | Repository tree as specified; modular; notebooks import from `src/` | ✅ | tree in README; + `tests/`, `scripts/`, `data/splits/` |
| 6.1 | README: problem, dataset link, results table, exact commands | ✅ | `README.md` |
| 6.1 | Seeds, pinned versions, one command for the test metrics | ✅ | seed 42 / noise seeds 0–2; `requirements.txt` pinned; `python -m src.evaluate --split test --all` |
| 6.1 | Meaningful commits from every member throughout | 👥 | commit plan in the weekly notes |
| 6.1 | Docstrings, lines ≤ 95, no hard-coded paths, no warnings, BGR→RGB | ✅ | flake8 clean (CI), paths from `ROOT`, notebooks run without warnings |
| 6.2 | Report 8–10 pages IEEE, 10 sections, numbered figures, reproducible numbers | ✅ | `report/report.pdf` (IEEEtran in Overleaf; numbers checked against the CSV files) |
| 6.3 | 10-minute pitch, everyone speaks; demo; defense | ✅ / 👥 | `report/slides.pdf` (+ `.pptx`), one block per member; rehearse twice |
| 6.4 | One repo link, final commit tagged v1.0, report and slides in `report/` | ✅ / 👥 | files in `report/`; tag after the team pushes |
| 7 | Bonus: unit tests + CI; deployed demo | ✅ / 👥 | `.github/workflows/tests.yml`; deploy `app.app` to a Hugging Face Space for the public demo |
| 8 | Original work, cite sources; no one-call detector | ✅ | report references; no detector library used |
| 8 | AI assistants: say where used | ✅ | report §VIII, "Use of AI assistants" |
| 8 | Data ethics | ✅ | report §VIII (plates are personal data; CC0 web photos) |

**Still open for the team:** GitHub accounts and commits, the tag `v1.0`,
presentation rehearsal, optional public demo link.
