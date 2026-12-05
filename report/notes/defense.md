# Defense preparation (W14-T5): the Part 10 questions, answered with our numbers

> Team: M1 = Habiba Ahmed, M2 = Saja Ayman, M3 = Sagda Mahmoud, M4 = Haneen Ehab.

Practise without notes. Every number below is in the repository (file in brackets).

## Everyone

**1. Problem, user, cost, why IoU.** A plate reader needs the plate's box. A box that cuts
the plate drops characters (wrong car fined); a box on the grille gives garbage; a miss
means a person must handle the car. IoU = |P∩G|/|P∪G| punishes too-small and too-large
boxes in one number and is 0 for a miss; detection = IoU ≥ 0.5 (PASCAL VOC). Two
annotations of the same photo agree only to IoU 0.80, so 0.5 is a fair "found" rule
(`report/notes/problem.md`, notebook 01 2A).

**2. Dev/test separation.** 70/30, seed 42, *group-aware*: 433 images are 297 photos;
copies (correlation of 32×32 thumbnails > 0.95) stay on one side (0 groups across). Proof
the test set was not used: `evaluate.py` refused `--split test` until `final.yaml` had
`frozen: true`; every study/ablation row in `experiments/log.csv` has split = dev; the final
choice table is dev only (`w13_final_candidates.csv`); fixes were tested on dev only.

**3. Baselines and gain.** Trivial: gray > 127, largest object. Simple: Otsu + 3×3 opening,
largest object. Test: 0.076 / 0.081 mean IoU (5.4 % found). Final: **0.308 / 33.8 %**,
about 4× (`experiments/test_summary.csv`).

**4. Final pipeline, type and range after each stage** (`report/figures/block_C.png`):
load (PNG uint8/16, 3–4 ch → gray uint8 0–255, W = 400) → Gaussian 5×5 (uint8) →
|Sobel-x| float ≥ 0 → scaled by its 99.5th percentile, clipped (uint8 0–255) → Otsu t;
binaries at t, 1.5t, 2t (uint8 {0,255}) → closing 9×3/17×3/31×5 + opening 3×3 (9 masks,
{0,255}) → objects passing area 0.23–14.6 %, aspect 1.39–5.0, extent ≥ 0.45 → box with the
highest (char transitions × gray std) → box (x1,y1,x2,y2) ÷ scale → original pixels.

**5. Why Sobel-x; why a wide short closing.** Characters are vertical strokes repeated
along x: plate spectra have 5.25× more energy along the u axis than near v (background
1.57). Sobel-x ignores the horizontal bumper/grille edges. Study: Sobel-x 0.394 > Sobel
magnitude 0.375 > LoG 0.327 (dev). The strokes are side by side with small horizontal gaps,
so a wide, flat rectangle joins them without gluing the plate to rows above or below; three
widths because plates are 22–204 px wide (single 17×3: 0.337; multi-scale: 0.394).

**6. Most common failure, stage, fix.** "Rejected by the selection rules" (31 of 86 test
failures; 51 of 161 on dev): the plate became an object but a 5th–95th-percentile rule
removed it (close-up > 14.6 % of the image, blob wider than 5:1, ring-shaped blob with
extent < 0.45). Stage: selection rules (M4). Fixes tested on dev: wider rules (1st–99th
pct), extent of the hole-filled object, score × Otsu separability η: at most +0.002 IoU,
because the freed plates now lose to texture at the score. Proposed v1.1: a
character-height check in the score (strokes span 50–80 % of a plate's height).

**7. Commits + one NumPy implementation line by line.** Each member: open your own file
and explain it (see the per-member list below).

## M1 · Habiba Ahmed (data, metrics, pipelines, final choice, robustness)
1. *70/30 and seed 42*: the spec's example split; a fixed seed makes the split
   reproducible and it was made once. *Resizing*: every box is multiplied by the same
   scale = 400 / original width; predictions are divided by it (round-trip error ≤ 1 px).
2. *PSNR/IoU by hand*: a = [[0,0],[0,0]], b = [[0,0],[0,10]]: MSE = 100/4 = 25,
   PSNR = 10 log10(255²/25) = 34.15 dB. P = (0,0,4,4), G = (2,2,6,6): 4/28 = 0.143.
   PSNR is infinite for identical images (MSE = 0, division by zero).
3. *Resolution/gray levels*: at 200 px wide the median plate is 13 px tall and still
   localizable; at 100 px the characters merge; 8 gray levels keep the edge signal (96 %
   of plates edge-dense) → lowest usable ≈ 200 px and 8 levels; we keep 400 px for the 10-px
   plates. *Largest object*: the spec's simple baseline + the box ground truth: the
   simplest decision rule that turns a binary image into one box.

## M2 · Saja Ayman (enhancement, restoration)
1. *Equalization on a 3×3*: values 50,50,100 / 100,100,150 / 150,200,200 → counts 2,3,2,2,
   cdf 2,5,7,9; s = round((cdf − 2)·255/7) → 0, 109, 182, 255.
2. *Median vs mean*: salt is an outlier; the median of 10,20,30,40,255,60,70,80,90 is 60, the
   mean 73. Dev PSNR at p = 0.05: median 29.6 dB, mean 24.1 dB. *Contraharmonic*:
   Q > 0 removes pepper (dark impulses), Q < 0 removes salt; with both present each sign
   amplifies the other type (14.1 / 13.0 dB vs 17.8 input).
3. *Gamma < 1* brightens dark images (expands the dark range); gamma 0.5 cost IoU
   (0.348) because it compresses the bright range where many plates are. *Laplacian*
   = second derivative; g = f − ∇²f sharpens edges but also texture and noise: IoU 0.363;
   gradient sharpening 0.160 (every edge becomes a bright halo).

## M3 · Sagda Mahmoud (frequency, segmentation)
1. *Centre + log*: fftshift puts the DC term in the middle so low frequencies are central;
   log(1 + |F|) compresses the huge range of magnitudes. Plate energy lies along the u axis
   (ratio 5.25).
2. *Ringing*: the ideal filter is a sharp step in frequency, whose spatial kernel is a
   sinc with oscillating side lobes; the Gaussian's kernel is a Gaussian (no lobes).
   Measured on a step at D0 = 5 %: ideal overshoot 18.4 gray levels, Butterworth n = 2 5.4,
   Gaussian 0. Higher Butterworth order → sharper cutoff → more ringing (n = 1: 0,
   n = 2: 5.4, n = 4: 10.9, n = 8: 13.7). *D0*: smaller D0 blurs more; at 5 % the strokes
   vanish (IoU 0.135–0.217), at 20 % the result equals the spatial Gaussian.
3. *Otsu* tries every t and keeps the one with the largest between-class variance
   ω0 ω1 (μ0 − μ1)² (hand example: t = 60). *Detectors*: Roberts 2×2 diagonal differences
   (noisy), Prewitt 3×3 equal weights, Sobel 3×3 with centre weight 2 (some smoothing),
   LoG = Gaussian then Laplacian (zero crossings, all directions). *Hough*: every edge pixel
   votes for all lines ρ = x cos θ + y sin θ through it; peaks are lines (A7: removing long
   lines gave no gain).

## M4 · Haneen Ehab (morphology, selection, evaluation, failures, demo)
1. *5×5 by hand*: a 3×3 block eroded by a 3×3 square → 1 pixel; dilated → all 25.
   Row [1,0,1,0,1] with a 1×3 SE: closing → all ones (strokes joined), opening → all zeros.
   Order matters: opening first erases thin strokes before they can be joined (A6: 0.245
   vs 0.394).
2. *Hole filling*: flood the background from the border; whatever is not reached and not
   object is a hole → set to 1. *Labelling*: scan, give each unvisited object pixel a new
   label and flood its neighbours (BFS); 8-connectivity joins diagonal neighbours (the
   diagonal blocks example: 1 object with 8-conn., 3 with 4-conn.).
3. *Selection rules*: area 0.23–14.6 % and aspect 1.39–5.0 are the 5th–95th percentiles of
   the dev plates (`experiments/w10_gt_percentiles_dev.csv`); extent ≥ 0.45 keeps solid
   blobs; then the highest (char transitions × std) wins. *Two plates*: the image IoU is
   the IoU with the best-matching plate (`metrics.image_iou`); a missed plate scores 0.
