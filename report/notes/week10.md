# Week 10: baselines ready (what was done and who commits what)

> Team: M1 = Habiba Ahmed, M2 = Saja Ayman, M3 = Sagda Mahmoud, M4 = Haneen Ehab.

> Snapshot written at the end of that week. The final state of every requirement is in
> `report/notes/compliance.md`.

All numbers come from `notebooks/01_image_analysis.ipynb` and `experiments/*.csv`.

## Changes to the code base
| File | Change | Why |
|---|---|---|
| `src/data.py` | `to_bgr_u8`: 16-bit -> top 8 bits; RGBA composited onto white | 323 of 433 files are RGBA (315 of them 16-bit); cut-out cars had black/garbage backgrounds |
| `src/data.py` | `duplicate_groups` + group-aware `make_split` | 433 images = 297 photos; copies crossed dev/test |
| `scripts/make_split.py` | uses the groups, writes `duplicate_groups.txt` | split fixed once |
| `tests/test_data.py` | tests for alpha/16-bit loading and group split | |
| `configs/*.yaml` | width 640 -> 400 | median width is 400 (640 upscaled every image) |
| `configs/noise.yaml` | added speckle and Poisson levels | spec 3.2 lists 4 noise models; levels matched at ~10/20/30 gray levels |
| `configs/pipeline_c.yaml` | aspect 1.39-5.0, area 0.0023-0.146 | 5th-95th pct of dev GT boxes (W10-T8) |

## Split history (state this in the report)
A first purely random split was made and discarded the same day, before any tuning or
any use of the test set, when near-duplicates were found across it. Baselines were re-run
on the final group-aware dev set (log rows R0001, R0002).

## Suggested commits (one branch and PR per task, reviewer as in the playbook)
| Member | Branch | Files |
|---|---|---|
| M1 | feat/data-loading | src/data.py, tests/test_data.py, scripts/make_split.py, data/splits/* |
| M1 | feat/degrade | configs/noise.yaml |
| M1 | feat/baselines | configs/baseline_*.yaml, configs/pipeline_*.yaml (width), experiments/log.csv, experiments/w10_baselines_* |
| M1 | feat/resolution-study | notebook section 1H, experiments/w10_resolution_study.csv, w10_graylevel_study.csv |
| M2 | feat/eda-spatial | notebook sections 1A-1F, figures fig01-fig06 |
| M3 | feat/eda-frequency | notebook section 1G, figures fig07-fig08 |
| M4 | feat/gt-check | notebook section 2B, experiments/w10_gt_*, configs/pipeline_c.yaml, fig11, fig12 |
| all | docs/findings | notebook section 4 (findings table), README results table |

The notebook is a single file, so commit it in this order (each person adds his
sections on top of the previous merge) or let M1 commit it and have each owner commit
his figures and CSVs.

## Open item
M4 fills `experiments/w10_gt_check_sheet.csv` after looking at Fig. 11.
