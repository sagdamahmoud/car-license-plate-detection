# Hand-worked examples (spec 3.4, W12-T2)

> Team: M1 = Habiba Ahmed, M2 = Saja Ayman, M3 = Sagda Mahmoud, M4 = Haneen Ehab.

One small example per NumPy implementation, worked on paper. The same patch is fed to
the code in `tests/test_hand_examples.py`, which asserts exactly these numbers
(`pytest -q tests/test_hand_examples.py`). Formulas used: output size
= (N − F + 2P)/S + 1, PSNR = 10 log10(255²/MSE), IoU = |A ∩ B| / |A ∪ B|.
The metric examples (MSE, PSNR, box IoU) are in notebook 01, section 2E.

---------------------------------------------------------------------------------------

## M1 · Data

### 1. Gray conversion `data.rgb_to_gray` (0.299 R + 0.587 G + 0.114 B)

| pixel (R, G, B) | computation | gray |
|---|---|---|
| (200, 100, 50) | 59.8 + 58.7 + 5.7 = 124.2 | **124** |
| (0, 0, 255) | 0 + 0 + 29.07 | **29** |
| (255, 255, 255) | 255 × (0.299 + 0.587 + 0.114) = 255 × 1 | **255** |
| (10, 20, 30) | 2.99 + 11.74 + 3.42 = 18.15 | **18** |

Blue counts least because the eye is least sensitive to it; the weights sum to 1, so
white stays 255.

### 2. Nearest-neighbour downsampling and quantization `data.downsample`, `data.quantize`

```
img = [[10, 50,  90, 130],
       [20, 60, 100, 140],
       [30, 70, 110, 150],
       [40, 80, 120, 160]]
```
Downsampling by k = 2 keeps rows 0, 2 and columns 0, 2 (`img[::2, ::2]`):
**[[10, 90], [30, 110]]**, size 4 / 2 = 2 per axis.

Quantizing to L = 4 levels: step = 256 / 4 = 64, value → (value // 64) × 64.
First row 10, 50, 90, 130 → **0, 0, 64, 128**; the downsampled image becomes
**[[0, 64], [0, 64]]**.

---------------------------------------------------------------------------------------

## M2 · Enhancement and restoration

### 3. Convolution / mean filter `enhancement.conv2d` with a 3×3 box kernel

```
P = [[10, 10,  10, 10, 10],
     [10, 10,  10, 10, 10],
     [10, 10, 100, 10, 10],
     [10, 10,  10, 10, 10],
     [10, 10,  10, 10, 10]]      kernel = 1/9 × ones(3, 3)
```
Without padding: output size = (5 − 3 + 0)/1 + 1 = **3 × 3**. Every 3×3 window
contains the centre pixel, so every output = (8 × 10 + 100)/9 = **20**.
With 'same' size and reflect padding the corner window is all 10 → **10**; the centre
stays **20**. The single bright pixel is spread over a 3×3 area at 1/9 of its height,
which is why a mean filter blurs impulses instead of removing them.

### 4. Histogram equalization `enhancement.hist_equalize`

```
img = [[ 50,  50, 100],
       [100, 100, 150],
       [150, 200, 200]]     (9 pixels)
```
| r | count | cdf | s = round((cdf − cdf_min) × 255 / (9 − cdf_min)), cdf_min = 2 |
|---|---|---|---|
| 50 | 2 | 2 | 0 |
| 100 | 3 | 5 | round(3 × 255 / 7) = round(109.3) = **109** |
| 150 | 2 | 7 | round(5 × 255 / 7) = round(182.1) = **182** |
| 200 | 2 | 9 | **255** |

Output **[[0, 0, 109], [109, 109, 182], [182, 255, 255]]**: the four levels are spread
over the whole 0–255 range, the most frequent one (100) gets the biggest step.

### 5. Median filter vs mean with a salt pixel `restoration.median_filter`

```
p = [[10,  20, 30],
     [40, 255, 60],
     [70,  80, 90]]
```
Sorted window: 10 20 30 40 **60** 70 80 90 255 → median **60** (the salt is ignored).
Mean: (10+20+30+40+255+60+70+80+90)/9 = 655/9 = 72.8 → **73** (pulled up by the salt).

---------------------------------------------------------------------------------------

## M3 · Frequency and segmentation

### 6. Sobel-x `segmentation.sobel_x` on a 5×5 patch (see also notebook 03)

```
P = [[10, 10,  10, 200, 200],     Kx = [[-1, 0, 1],
     [10, 10,  10, 200, 200],           [-2, 0, 2],
     [10, 10,  10, 200, 200],           [-1, 0, 1]]
     [10, 10, 200, 200, 200],
     [10, 10, 200, 200, 200]]
```
Output size (5 − 3)/1 + 1 = 3. Top-left window is all 10 → **0**. Top-middle window:
left column 10s, right column 200s → (−1 −2 −1)·10 + (1 + 2 + 1)·200 = **760**.
Middle-left window: right column 10, 10, 200 → −10 + 10 − 20 + 20 − 10 + 200 = **190**.
Full result **[[0, 760, 760], [190, 760, 570], [570, 760, 190]]**: the strongest answers
lie on the vertical step, the kind of edge a plate character makes.

### 7. Otsu threshold `segmentation.otsu_threshold`

```
img = [[ 20,  20,  20],
       [ 20,  60,  60],
       [200, 200, 200]]      counts: 20 → 4, 60 → 2, 200 → 3
```
σ_B²(t) = ω₀ ω₁ (μ₀ − μ₁)², class 0 = gray ≤ t.

| t | ω₀ | μ₀ | ω₁ | μ₁ | σ_B² |
|---|---|---|---|---|---|
| 20 | 4/9 | 20 | 5/9 | (2·60 + 3·200)/5 = 144 | (20/81)·124² = **3796.5** |
| 60 | 6/9 | (4·20 + 2·60)/6 = 33.3 | 3/9 | 200 | (18/81)·166.7² = **6172.8** |

The maximum is at **t = 60**: foreground (gray > 60) = the bottom row. OpenCV gives the
same t. (A constant image has σ_B² = 0 everywhere; then t = 0, like OpenCV.)

### 8. DFT and the frequency filters `frequency.*`

f = [[1, 2], [3, 4]], F(u, v) = Σ f(x, y) e^{−j2π(ux/2 + vy/2)}, and e^{−jπ} = −1:

* F(0,0) = 1 + 2 + 3 + 4 = **10** (the sum = mean × 4, the DC term)
* F(0,1) = (1 − 2) + (3 − 4) = **−2**  (change along x)
* F(1,0) = (1 + 2) − (3 + 4) = **−4**  (change along y)
* F(1,1) = 1 − 2 − 3 + 4 = **0**

The inverse DFT returns [[1, 2], [3, 4]] exactly. At the cutoff (D = D0) the low-pass
filters give: ideal **1** (and 0 just outside, a step that causes ringing),
Butterworth n = 2: 1/(1 + 1⁴) = **0.5**, Gaussian: e^{−1/2} = **0.607**.

---------------------------------------------------------------------------------------

## M4 · Morphology and objects

### 9. Erosion and dilation, 3×3 square SE `morphology.erode`, `morphology.dilate`

```
A = [[0,0,0,0,0],
     [0,1,1,1,0],
     [0,1,1,1,0],
     [0,1,1,1,0],
     [0,0,0,0,0]]
```
Erosion keeps a pixel only if the whole 3×3 SE fits inside A: only the centre
→ **one pixel at (2, 2)**. Dilation sets a pixel if the SE touches A anywhere: every
pixel of the 5×5 is within one step of the block → **all 25 pixels**.

### 10. Closing joins strokes, opening removes them (1×3 SE)

Row [1, 0, 1, 0, 1] (three character strokes with 1-pixel gaps):
closing = dilation [1,1,1,1,1] then erosion (outside counts as 1) → **[1,1,1,1,1]**,
the strokes are joined into one bar, which is exactly how the plate becomes one blob.
Opening = erosion first: no stroke is 3 wide → [0,0,0,0,0] → **all removed**.

### 11. Hole filling `morphology.fill_holes`

A 3×3 ring with an empty centre at (2, 2): the background is flooded from the image
border; (2, 2) cannot be reached, so it is a hole and becomes object → **9 pixels**.

### 12. Connected components, 8- vs 4-connectivity `morphology.label_components`

```
[[1,1,0,0,0],
 [1,1,0,0,0],
 [0,0,1,0,0],
 [0,0,0,1,1],
 [0,0,0,1,1]]
```
8-connectivity (diagonals count): the three parts touch at corners → **1 object of
9 pixels**. 4-connectivity: **3 objects** (4 + 1 + 4 pixels).

### 13. Character transitions `morphology.char_transitions` (plate score)

A 4 × 9 crop of vertical stripes 255, 0, 255, …, 255. Otsu splits 0 / 255; the middle
half of the rows (rows 1 and 2) each change value **8 times** → score **8.0**. A uniform
crop gives **0**. A real 7-character plate gives about 14 to 20 (dev median 18).

### 14. Boundary extraction `morphology.boundary` (Week 13, plate outline in the demo)

β(A) = A − (A ⊖ B) with a 3×3 square B. For the 3×3 block of example 9, the erosion keeps
only the centre, so the boundary is the block minus its centre: **the 8-pixel ring**.

### 15. Otsu separability `morphology.otsu_separability` (Week 13, fix 3)

η = σ²_B / σ²_T at the Otsu threshold. A crop with only two gray levels (0 and 200, half
each): all variance is between the classes → **η = 1**. A uniform ramp 0…255: splitting at
the middle gives σ²_B = ¼·128² ≈ 4096 of σ²_T = (256² − 1)/12 ≈ 5461 → **η ≈ 0.75**.
