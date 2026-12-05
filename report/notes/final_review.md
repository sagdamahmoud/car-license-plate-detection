# Final review (all weeks against the spec and the playbook)

The review went through every week and every task, compared the project with the spec
(11 pages) and the playbook (Part 11, 66 requirements), and fixed what was missing or
inconsistent. The full requirement-by-requirement check is `compliance.md`.

## Removed (not used by any result)
* `src/variants.py`, `scripts/make_variants.py`, `scripts/run_variants.py`,
  `tests/test_variants.py`: a starter "dataset variants" framework (rotation, bad angle…)
  that no experiment used.
* `scripts/make_noisy.py`: wrote noisy copies to disk; all degradation is done in memory by
  `data.degrade` with fixed seeds.
* LaTeX build files and the old `auto_category` failure guess in `src/evaluate.py`.

## Added (required by the spec or the playbook, previously missing)
| Requirement | Where |
|---|---|
| Laplacian and gradient sharpening compared (spec 3.4 enhancement) | `study:sharpening`, `experiments/w12_sharpening.csv`, NB03 §5, report |
| Measurement output table for every test image: labelling, count, area, box, decision (spec 3.4) | `src/evaluate.output_table`, `experiments/test_output_table.csv`, NB02 §3 |
| Failure analysis for every pipeline (spec role 6) | `src/evaluate.failure_type`, `experiments/test_failures_by_pipeline.csv`, NB02 §6.1, report |
| Failure analysis inside `src/evaluate.py`, Hough inside `src/segmentation.py` (spec 6.1 tree) | `evaluate.diagnose_failure`, `segmentation.remove_long_lines` (+ tests) |
| Pinned versions (spec 6.1, rubric) | `requirements.txt` |
| CI with lint + tests (bonus) | `.github/workflows/tests.yml` |
| Dataset criteria table with our own counts (W9-T4) | `data/README.md` |
| Problem statement document (W9-T5) | `report/notes/problem.md` |
| Colab setup notebook (W9-T6) | `notebooks/00_colab_setup.ipynb` |
| AI-tools statement (spec rule 8) | report, before the contributions table |
| Slides (spec 6.3/6.4) | `report/slides.pptx`, `report/slides.pdf` |
| Defense preparation (W14-T5) | `report/notes/defense.md` |

## Corrected (consistency between weeks)
* Report renamed to `report/report.tex` / `report.pdf` (playbook name).
* NB03 said sharpening would be "studied in Week 13", but it never was. It is now studied,
  and its tables include it.
* NB03 called the frequency Gaussian "the one non-identical pair", but two functions also
  differ by one gray level (OpenCV rounding). Reworded.
* Hard-coded counts (unit tests, log rows) replaced by computed values or current numbers.
* `hough_lines` had the same array-shape bug as the A7 crash; fixed and tested.
* Weekly notes marked as snapshots; README describes the final state.

## Verified after the changes
* The refactored diagnosis reproduces the test and dev failure tables exactly.
* The frozen final pipeline reproduces every test IoU exactly (max difference 0).
* 72 unit tests pass without the dataset. flake8 (95 characters) is clean. The three
  notebooks run with no error or warning.
* Every number in the report and slides was checked against the CSV files.

## Left for the team (cannot be done from the repository)
GitHub accounts and commits per the weekly commit plans,
the tag `v1.0`, two timed rehearsals, and optionally a public demo (Hugging Face Space).
