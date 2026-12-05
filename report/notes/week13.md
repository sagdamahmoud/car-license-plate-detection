# Week 13: results frozen (what was done, deviations, who commits what)

> Team: M1 = Habiba Ahmed, M2 = Saja Ayman, M3 = Sagda Mahmoud, M4 = Haneen Ehab.

All numbers: `notebooks/02_results.ipynb`, `experiments/w13_*.csv`, `experiments/test_*.csv`,
`experiments/robustness*.csv`, `experiments/log.csv`. Report: `report/report.pdf`.

## Checkpoint status
| Spec item | Status | Where |
|---|---|---|
| Ablations (>= 4) | 9 done (A1-A9) | `scripts/run_ablations.py`, `experiments/w13_A*.csv`, notebook 02 sec. 1 |
| Final pipeline chosen on dev | reference C; rule fixed before the table | `scripts/choose_final.py`, `experiments/w13_final_candidates.csv` |
| Final config, every parameter | `configs/final.yaml`, `frozen: true` | unit test checks it equals pipeline_c |
| Test evaluation, once | done | `experiments/test_per_image.csv`, `test_summary.csv`, `test_run_console.txt` |
| 3 noise levels x 3 seeds | 4 noise models, test set | `experiments/robustness.csv` |
| Restoration MSE/PSNR per test image | median (s&p), Wiener (blur) | `experiments/test_restoration_*.csv` |
| Failure analysis >= 20 images | all 86 diagnosed, 36 inspected by eye | `experiments/test_failures*.csv`, `figures/w13/failures_*.png` |
| Most common failure + fix | rules rejection; 3 fixes tested on dev, none adopted | `scripts/test_fix.py`, `experiments/w13_fix_dev.csv` |
| Entry point + demo + timing | `src/run_pipeline.py`, `app/app.py` (Gradio), per-stage ms | screenshots `figures/w13/demo_*.png` |
| Report draft | 9 pages, IEEE layout, compiles | `report/report.tex`, `report/report.pdf` |

## Headline numbers
| | Dev | Test |
|---|---|---|
| Best baseline | 0.060 / 3.0 % | 0.081 / 5.4 % |
| Final (= C) | 0.394 / 46.9 % | **0.308 / 33.8 %**, 44 of 148 plates, 97 photos: 0.267 |

## Deviations to state in the report (honesty is graded)
1. First random split replaced (Week 10, before any tuning) by a group-aware split.
2. Log: one crashed partial A7 row removed (re-run after fixing the Hough array shape);
   nine rows from two earlier runs of `test_fix.py` removed because its final run repeats
   them with identical numbers.
3. Dev -> test drop of 0.086 IoU: part of C's design was fitted to dev.
4. The proposed fixes were tested on dev only; the test set was not used again.

## Code changes this week
| File | Change |
|---|---|
| `src/pipeline.py` | optional restoration pre-filter (A2), Hough line removal (A7) |
| `src/restoration.py` | PSFs, blur, inverse filter, Wiener filter (A9) + test |
| `src/morphology.py` | `boundary` (plate outline), `otsu_separability`, filled extent (fixes) + tests |
| `src/evaluate.py` | full summary (unique photos, per-plate recall, best/worst names), stage times, logs test rows |
| `src/run_pipeline.py` | `--out`, boundary outline, candidates image, per-stage ms incl. loading |
| `app/app.py` | Gradio Blocks app: every stage, decision, timing, 3 test examples |
| `scripts/` | `run_ablations`, `choose_final`, `run_robustness` (4 models), `eval_restoration_test`, `failure_analysis`, `test_fix` |

## Suggested commits (one branch and PR per task)
| Member | Branch | Files |
|---|---|---|
| M2 | exp/ablation-a1, exp/ablation-a2, exp/ablation-a9 | run_ablations.py (A1, A2, A9), src/restoration.py (Wiener), w13_A1/A2/A9* |
| M3 | exp/ablation-a3, exp/ablation-a4 | run_ablations.py (A3, A4), w13_A3/A4 |
| M4 | exp/ablation-a5, exp/ablation-a6 | run_ablations.py (A5, A6), w13_A5/A6 |
| M1 | exp/ablation-a7, exp/ablation-a8 | src/pipeline.py (prefilter, Hough), w13_A7/A8 |
| M1 | feat/final-config | configs/final.yaml, scripts/choose_final.py, tests/test_pipeline.py — commit message 'Freeze final config' |
| M4 | feat/evaluate | src/evaluate.py, experiments/test_* |
| M1 | exp/robustness | scripts/run_robustness.py, experiments/robustness* |
| M4 (all help) | docs/failures | scripts/failure_analysis.py, scripts/test_fix.py, src/morphology.py (fixes), experiments/*failures* |
| M4 | feat/demo | src/run_pipeline.py, app/app.py, demo screenshots |
| all | docs/report-<section> | report/report.tex (each his sections, Part 9.1 of the playbook) |
| M4 | docs/results-notebook | notebooks/02_results.ipynb |

## Still to do (Week 14)
See `report/notes/final_review.md` and the 👥 rows of `report/notes/compliance.md`.
