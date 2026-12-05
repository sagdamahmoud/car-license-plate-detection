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
