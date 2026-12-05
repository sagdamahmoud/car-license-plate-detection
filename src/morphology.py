"""Binary morphology, hole filling, labelling and candidate selection."""
from collections import deque

import cv2
import numpy as np


def structuring_element(shape, w, h):
    """w x h structuring element (bool): 'rect', 'ellipse' or 'cross'."""
    code = {"rect": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE,
            "cross": cv2.MORPH_CROSS}[shape]
    return cv2.getStructuringElement(code, (w, h)).astype(bool)


def erode(binary, se):
    """Binary erosion; outside the image counts as 1 (like OpenCV default)."""
    se = np.asarray(se, dtype=bool)
    kh, kw = se.shape
    p = np.pad(binary.astype(bool), ((kh // 2,), (kw // 2,)), constant_values=True)
    out = np.ones(binary.shape, dtype=bool)
    for i in range(kh):
        for j in range(kw):
            if se[i, j]:
                out &= p[i:i + binary.shape[0], j:j + binary.shape[1]]
    return out


def dilate(binary, se):
    """Binary dilation; outside the image counts as 0."""
    se = np.asarray(se, dtype=bool)
    kh, kw = se.shape
    p = np.pad(binary.astype(bool), ((kh // 2,), (kw // 2,)), constant_values=False)
    out = np.zeros(binary.shape, dtype=bool)
    for i in range(kh):
        for j in range(kw):
            if se[i, j]:
                out |= p[i:i + binary.shape[0], j:j + binary.shape[1]]
    return out


def opening(binary, se):
    """Erosion then dilation: removes thin objects."""
    return dilate(erode(binary, se), se)


def closing(binary, se):
    """Dilation then erosion: joins close objects, fills small gaps."""
    return erode(dilate(binary, se), se)


def fill_holes(binary):
    """Flood the background from the border; whatever is not reached is object."""
    b = binary.astype(bool)
    h, w = b.shape
    reach = np.zeros_like(b)
    q = deque((y, x) for y in range(h) for x in (0, w - 1) if not b[y, x])
    q.extend((y, x) for x in range(w) for y in (0, h - 1) if not b[y, x])
    for y, x in q:
        reach[y, x] = True
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and not b[ny, nx] and not reach[ny, nx]:
                reach[ny, nx] = True
                q.append((ny, nx))
    return ~reach


def label_components(binary):
    """8-connected labelling with BFS. Returns (n_labels incl. background, labels)."""
    b = binary.astype(bool)
    labels = np.zeros(b.shape, dtype=np.int32)
    n = 0
    for y, x in zip(*np.nonzero(b)):
        if labels[y, x]:
            continue
        n += 1
        labels[y, x] = n
        q = deque([(y, x)])
        while q:
            cy, cx = q.popleft()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = cy + dy, cx + dx
                    if (0 <= ny < b.shape[0] and 0 <= nx < b.shape[1]
                            and b[ny, nx] and not labels[ny, nx]):
                        labels[ny, nx] = n
                        q.append((ny, nx))
    return n + 1, labels


def remove_small_objects(binary, min_area):
    """Keep only connected objects with area >= min_area. uint8 {0,255}."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (binary > 0).astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def components(binary):
    """List of dicts (x, y, w, h, area) for every object, label 0 excluded."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(
        (binary > 0).astype(np.uint8), connectivity=8)
    return [dict(x=int(s[0]), y=int(s[1]), w=int(s[2]), h=int(s[3]), area=int(s[4]))
            for s in stats[1:n]]


def largest_box(binary):
    """Bounding box (x1, y1, x2, y2) of the largest object, or None."""
    comps = components(binary)
    if not comps:
        return None
    c = max(comps, key=lambda d: d["area"])
    return (c["x"], c["y"], c["x"] + c["w"], c["y"] + c["h"])


def select_plate(binary, edges, cfg):
    """Pick the best plate-like object by area fraction, aspect, extent, density.

    score = edge density x extent. Returns box (x1, y1, x2, y2) or None.
    """
    img_area = binary.shape[0] * binary.shape[1]
    best, best_score = None, -1.0
    for c in components(binary):
        x, y, w, h = c["x"], c["y"], c["w"], c["h"]
        frac, aspect, extent = w * h / img_area, w / h, c["area"] / (w * h)
        if not cfg["min_area_frac"] <= frac <= cfg["max_area_frac"]:
            continue
        if not cfg["aspect_min"] <= aspect <= cfg["aspect_max"]:
            continue
        if extent < cfg["min_extent"]:
            continue
        score = edges[y:y + h, x:x + w].mean() / 255.0 * extent
        if score > best_score:
            best, best_score = (x, y, x + w, y + h), score
    return best


def char_transitions(crop):
    """Mean number of dark/bright changes per row across the middle half of a crop.

    The crop is binarised with its own Otsu threshold (NumPy, segmentation.py); a
    plate row crosses every character twice, so a plate with 7 characters gives
    about 14 changes, while a smooth or a single-stripe region gives 0 to 4.
    """
    from src.segmentation import otsu_threshold
    h = crop.shape[0]
    if h < 4 or crop.shape[1] < 4:
        return 0.0
    bw = crop > otsu_threshold(crop)
    rows = bw[h // 4:h - h // 4].astype(np.int8)
    return float(np.abs(np.diff(rows, axis=1)).sum(axis=1).mean())


def plate_score(gray, box, score="trans_contrast"):
    """Plate-likeness of a candidate box on the gray image (higher = more plate-like).

    'trans_contrast' = char_transitions x gray std inside the box (many characters,
    high contrast); 'transitions' = char_transitions only.
    """
    x1, y1, x2, y2 = box
    crop = gray[y1:y2, x1:x2]
    t = char_transitions(crop)
    if score == "trans_contrast_eta":
        return t * float(crop.std()) * otsu_separability(crop)
    return t * float(crop.std()) if score == "trans_contrast" else t


def otsu_separability(crop):
    """Otsu's effectiveness eta = between-class variance / total variance, in [0, 1].

    A plate has two clean gray levels (characters, background) -> eta near 1;
    texture (foliage, grille, windows) spreads over many levels -> lower eta.
    """
    from src.segmentation import otsu_threshold
    v = crop.astype(np.float64)
    total = v.var()
    if total == 0:
        return 0.0
    fg = v > otsu_threshold(crop)
    w1 = fg.mean()
    if w1 in (0.0, 1.0):
        return 0.0
    return float(w1 * (1 - w1) * (v[fg].mean() - v[~fg].mean()) ** 2 / total)


def _filled_extent(mask, c):
    """Extent of ONE object after filling its holes (fix of Week 13, W13-T5).

    A plate often becomes a ring (frame + joined characters) whose pixels cover less
    than half of its box; filled, it is a near-solid rectangle. Only this object is
    filled (inside its own box), so the other objects are not changed.
    """
    from scipy import ndimage
    x, y, w, h = c["x"], c["y"], c["w"], c["h"]
    crop = mask[y:y + h, x:x + w] > 0
    lab, _ = ndimage.label(crop, structure=np.ones((3, 3)))
    # the object is the label at its own first pixel (largest label in the crop)
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    obj = lab == ids[np.argmax(counts)]
    return float(ndimage.binary_fill_holes(obj).sum()) / (w * h)


def candidates(masks, img_shape, cfg):
    """Boxes of all objects in all masks that pass the area / aspect / extent rules.

    Duplicated boxes (the same object found at several levels) are kept once.
    """
    img_area = img_shape[0] * img_shape[1]
    out = {}
    for m in masks:
        for c in components(m):
            x, y, w, h = c["x"], c["y"], c["w"], c["h"]
            frac, aspect, extent = w * h / img_area, w / h, c["area"] / (w * h)
            if cfg.get("extent_filled", False) and extent < cfg["min_extent"]:
                extent = _filled_extent(m, c)
            if not cfg["min_area_frac"] <= frac <= cfg["max_area_frac"]:
                continue
            if not cfg["aspect_min"] <= aspect <= cfg["aspect_max"]:
                continue
            if extent < cfg["min_extent"]:
                continue
            out[(x, y, x + w, y + h)] = extent
    return list(out)


def select_plate_multi(masks, gray, edges, cfg):
    """Pick the best candidate over several binary masks.

    cfg['score']: 'trans_contrast' (default), 'transitions', or 'density_extent'
    (mean edge strength x extent, the first-draft rule). Returns (box or None, boxes).
    """
    boxes = candidates(masks, gray.shape, cfg)
    score = cfg.get("score", "trans_contrast")
    best, best_s = None, -1.0
    for b in boxes:
        if score == "density_extent":
            x1, y1, x2, y2 = b
            area = sum((m[y1:y2, x1:x2] > 0).sum() for m in masks[:1])
            s = edges[y1:y2, x1:x2].mean() / 255.0 * max(area, 1) / ((x2 - x1) * (y2 - y1))
        else:
            s = plate_score(gray, b, score)
        if s > best_s:
            best, best_s = b, s
    return best, boxes


def boundary(mask, se=None):
    """Boundary extraction: beta(A) = A minus (A eroded by B), 3x3 square B by default."""
    a = mask > 0
    se = np.ones((3, 3), bool) if se is None else se
    return a & ~erode(a, se)
