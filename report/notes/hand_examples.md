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
