# Weeks 11-12: stages working (what was done and who commits what)

> Team: M1 = Habiba Ahmed, M2 = Saja Ayman, M3 = Sagda Mahmoud, M4 = Haneen Ehab.

> Snapshot written at the end of that week. The final state of every requirement is in
> `report/notes/compliance.md`.

All numbers: `notebooks/03_stage_studies.ipynb`, `experiments/w12_*.csv`, `experiments/log.csv`.

## Results on dev (303 images)
| | Mean IoU | Found (IoU >= 0.5) |
|---|---|---|
| Baseline trivial / simple | 0.060 / 0.048 | 3.0 % / 2.0 % |
| Pipeline A | 0.140 | 12.9 % |
| Pipeline B | 0.161 | 16.8 % |
| Pipeline C (reference) | 0.394 | 46.9 % |

## Code changes
| File | Change | Why |
|---|---|---|
| `src/pipeline.py` | every stage configurable; multi-level candidates; stage timing | one-factor studies through the real code path |
| `src/morphology.py` | `char_transitions`, `plate_score`, `candidates`, `select_plate_multi` | the draft's edge-density score chose the plate in 18.8 % of images |
| `src/enhancement.py` | `gaussian_kernel` uses OpenCV's fixed tables for sigma = 0, size <= 7 | NumPy Gaussian differed from cv2.GaussianBlur by up to 4 levels |
| `src/segmentation.py` | `otsu_threshold` returns 0 on a constant image (like OpenCV) | it crashed on an all-NaN array (found by a hand example) |
| `src/evaluate.py` | refuses the test split until `final.yaml` has `frozen: true` | test-set discipline |
| `configs/pipeline_c.yaml` | new reference configuration | design history in notebook 03, section 1.4 |
| `configs/final.yaml` | provisional copy of C, `frozen: false` | run_pipeline / demo need a config |
| `scripts/run_studies.py` | all Week 11-12 studies, logged | spec 3.5 |
| `scripts/verify_numpy.py` | NumPy vs library on real dev images | spec 3.4 |
| `scripts/draw_block_diagrams.py` | block diagrams with dtype and range | spec 3.4 |
| `tests/test_hand_examples.py` | 13 hand-worked examples as tests | spec 3.4 |
| `report/notes/hand_examples.md`, `borders.md` | hand calculations, border table | report appendix |

## Suggested commits (one branch and PR per task)
| Member | Branch | Files |
|---|---|---|
| M1 | feat/pipelines-bc | src/pipeline.py, configs/pipeline_*.yaml, configs/final.yaml, src/evaluate.py (guard), scripts/draw_block_diagrams.py, report/figures/block_* |
| M1 | exp/design-c | scripts/run_studies.py (pipelines, design), experiments/w12_pipelines*, w12_design* |
| M2 | feat/enhancement | src/enhancement.py (Gaussian kernel fix), tests/test_enhancement.py |
| M2 | exp/smoothing, exp/restoration | experiments/w12_enhancement, w12_smoothing_*, w12_kernel_size*, w12_restoration |
| M3 | feat/segmentation | src/segmentation.py (Otsu fix), tests/test_segmentation.py |
| M3 | exp/frequency, exp/segmentation | experiments/w12_frequency*, w12_detectors, w12_thresholds |
| M4 | feat/morphology | src/morphology.py (selection), src/run_pipeline.py |
| M4 | exp/morphology | experiments/w12_se_*, w12_morph_steps |
| all | docs/hand-examples-<name> | each member's section of report/notes/hand_examples.md and tests/test_hand_examples.py |
| all | docs/borders | report/notes/borders.md |
| M1 | feat/verify | scripts/verify_numpy.py, experiments/w12_numpy_vs_library.csv |
| all | docs/notebook-03 | notebooks/03_stage_studies.ipynb (each owner his section) |

Every member must be able to explain the reference Pipeline C, in particular the
character-transition score (hand example 13) and why 3 closing widths are used.
