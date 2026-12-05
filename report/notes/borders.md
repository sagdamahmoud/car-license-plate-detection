# Border handling of every neighbourhood operation (spec 3.4, W12-T3)

> Team: M1 = Habiba Ahmed, M2 = Saja Ayman, M3 = Sagda Mahmoud, M4 = Haneen Ehab.

The NumPy version and the library version use the same rule, which is why the tests and
`scripts/verify_numpy.py` find identical results (`experiments/w12_numpy_vs_library.csv`).

| Operation | Owner | Library and its border | NumPy equivalent | Same result? |
|---|---|---|---|---|
| `conv2d`, mean, Gaussian, Laplacian sharpening | M2 | `cv2.filter2D` / `blur` / `GaussianBlur`: `BORDER_REFLECT_101` (…dcb\|abcd\|cba…) | `np.pad(mode="reflect")` | identical (float); ≤ 1 after uint8 rounding |
| Median filter | M2 | `cv2.medianBlur`: `BORDER_REPLICATE` (…aaa\|abcd\|ddd…) | `np.pad(mode="edge")` | identical |
| Max / min / midpoint / alpha-trimmed / geometric / harmonic / contraharmonic | M2 | (max = gray `cv2.dilate`, min = gray `cv2.erode`) | `np.pad(mode="reflect")` | max / min identical for 3×3* |
| Sobel, Prewitt, Laplacian, LoG | M3 | `cv2.Sobel` / `cv2.Laplacian`: `BORDER_REFLECT_101` | `conv2d` with `reflect` | identical |
| Roberts | M3 | (none in OpenCV) | `np.pad(mode="edge")` on the right/bottom | — |
| Frequency-domain filters | M3 | the DFT treats the image as periodic | zero-pad to 2M × 2N, filter, crop back | vs `GaussianBlur(BORDER_CONSTANT)`: max diff 0.4 gray levels |
| Erosion | M4 | `cv2.erode`: outside counts as 1 (does not erode the border) | `np.pad(constant_values=True)` | identical |
| Dilation | M4 | `cv2.dilate`: outside counts as 0 | `np.pad(constant_values=False)` | identical |
| Opening / closing | M4 | `cv2.morphologyEx`: as erosion and dilation | built from `erode` and `dilate` | identical |
| Hole filling | M4 | `scipy.ndimage.binary_fill_holes`: background connected to the border is not a hole | flood fill from every border background pixel | identical |
| Labelling | M4 | `cv2.connectedComponents(connectivity=8)` | BFS, 8 neighbours | same count and areas |

\* With a 3×3 window and REFLECT_101, the reflected pixels already lie inside the window,
so the max (min) over the padded window equals the max (min) over the pixels inside the
image, which is what OpenCV's morphology computes.

**Frequency filters and the border.** Zero padding avoids wrap-around (the right edge
bleeding into the left), but the filter also mixes the zeros into the border pixels, so
a low-passed image gets slightly darker near its edges. The spatial Gaussian of the
pipeline uses REFLECT_101 and has no such dark rim; this is one reason why the two are
compared in study A3 (spatial vs frequency smoothing).
