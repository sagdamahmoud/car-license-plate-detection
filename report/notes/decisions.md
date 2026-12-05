# Team decisions (recorded 2026-12-03, after the Week 12 checkpoint)

| # | Question | Decision | Consequence |
|---|---|---|---|
| 1 | Selection rule of Pipeline C | Keep area + shape rules **and** the character-transition x contrast score | State in the report that the score is a classical measurement (Otsu + counting changes along rows), not a learned model; hand example 13 explains it |
| 2 | Images with several plates | One box per image, scored against the best-matching plate | "Several plates" is a named failure category in Week 13 |
| 3 | Duplicate photos in the test score | Report all 130 test images (main result) **and** the 97 unique photos (second line) | W13-T3 evaluation script reports both |
| 4 | Hough transform | Add as an optional comparison in Week 13 (ablation A7) | M3 runs it on dev only |
