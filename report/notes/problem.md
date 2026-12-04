# Problem statement, input/output and metric (W9-T5, spec 3.1)

**Problem.** Automatic number-plate reading systems (parking gates, tolls, traffic
enforcement) first need to know *where* the plate is in a photo of a car. Our user is the
engineer of such a system: the pipeline receives one colour photo and outputs the bounding
box of the license plate, or the decision "no plate found", which is then passed to the
character-reading stage. A wrong output has a direct cost: a box that misses part of the
plate makes the reader drop characters and can charge or fine the wrong car; a box on the
grille or a sticker produces garbage; a missed plate means the car passes unrecorded and a
person must handle it.

| Item | Definition |
|---|---|
| Input | one colour photo (PNG, 225-600 px wide, 8- or 16-bit, RGB or RGBA); converted by one loader to 8-bit grayscale (uint8, 0-255) at width W = 400 px |
| Output | one box (x1, y1, x2, y2) in original pixel coordinates, or "no plate found" |
| Primary metric | box IoU = \|P ∩ G\| / \|P ∪ G\| with the best-matching ground-truth plate, averaged over the test images; a missed plate scores 0 |
| Secondary metrics | detection rate = % of images with IoU ≥ 0.5 (PASCAL VOC rule); per-plate recall; mean IoU over the 97 unique test photos |
| Split | 70 % development (303) / 30 % test (130), group-aware, seed 42, test used once |

**Why IoU.** Both kinds of error matter: a box too small cuts characters, a box too large
adds background text that confuses the reader. IoU punishes both in one number, is 0 for a
complete miss, and is the standard localization measure. The ground truth is boxes, so we
use box IoU. With several plates the image score is the IoU with the best-matching plate
(one box per image, team decision 2); multi-plate images are a failure category. The
detection rate is reported next to it because "found the plate in 3 of 10 images" is
easier to read than a mean IoU. Two annotations of the same plate agree only to IoU 0.80
(notebook 01, 2A), so IoU ≥ 0.5 is a fair "found" rule and ~0.8 a realistic ceiling.
