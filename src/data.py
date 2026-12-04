"""Loading, annotation parsing, splitting and controlled degradation."""
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np


def rgb_to_gray(rgb):
    """NumPy gray conversion 0.299R + 0.587G + 0.114B. uint8 in, uint8 out."""
    r, g, b = (rgb[..., i].astype(np.float64) for i in range(3))
    return np.clip(np.round(0.299 * r + 0.587 * g + 0.114 * b), 0, 255).astype(np.uint8)


def to_bgr_u8(raw):
    """Any decoded PNG/JPEG array -> 3-channel BGR uint8.

    16-bit files keep their top 8 bits (value >> 8, same as cv2.IMREAD_COLOR).
    RGBA files are alpha-composited onto white, as an image viewer shows them:
    out = a * rgb + (1 - a) * 255. Simply dropping alpha would show the hidden,
    meaningless colour values of transparent pixels (often black).
    """
    if raw.dtype == np.uint16:
        raw = (raw >> 8).astype(np.uint8)
    if raw.ndim == 2:
        return cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    if raw.shape[2] == 4:
        a = raw[..., 3:].astype(np.float64) / 255.0
        out = raw[..., :3].astype(np.float64) * a + 255.0 * (1.0 - a)
        return np.clip(np.round(out), 0, 255).astype(np.uint8)
    return raw[..., :3]


def load_image(path, width=None):
    """Load ONE image the same way everywhere in the project.

    Returns (gray uint8 0-255, rgb uint8 0-255, scale), scale = new_w / old_w.
    """
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(path)
    bgr = to_bgr_u8(raw)
    scale = 1.0
    if width is not None:
        scale = width / bgr.shape[1]
        bgr = cv2.resize(bgr, (width, round(bgr.shape[0] * scale)),
                         interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return gray, rgb, scale


def load_boxes(path, scale=1.0):
    """Read all plate boxes as (x1, y1, x2, y2) from PASCAL-VOC XML or from a
    Supervisely JSON annotation (the Dataset Ninja download). Scaled by `scale`."""
    path = Path(path)
    if path.suffix == ".json":
        boxes = _boxes_supervisely(path)
    else:
        root = ET.parse(path).getroot()
        boxes = []
        for obj in root.iter("object"):
            bb = obj.find("bndbox")
            boxes.append(tuple(int(float(bb.find(k).text))
                               for k in ("xmin", "ymin", "xmax", "ymax")))
    return [tuple(round(v * scale) for v in b) for b in boxes]


def _boxes_supervisely(path):
    """Supervisely annotation: objects[].points.exterior = [[x1, y1], [x2, y2]]."""
    ann = json.loads(Path(path).read_text())
    boxes = []
    for obj in ann.get("objects", []):
        pts = obj.get("points", {}).get("exterior", [])
        if len(pts) >= 2:
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            boxes.append((int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))))
    return boxes


IMG_EXT = (".png", ".jpg", ".jpeg")


def find_dataset(root):
    """Return (image_dir, annotation_dir) inside the downloaded dataset folder.

    Works for the Kaggle layout (images/, annotations/) and for the Supervisely
    layout of Dataset Ninja (<dataset>/img/, <dataset>/ann/).
    """
    root = Path(root)
    for img_name, ann_name in (("images", "annotations"), ("img", "ann")):
        img = next((p for p in root.rglob(img_name) if p.is_dir()), None)
        ann = next((p for p in root.rglob(ann_name) if p.is_dir()), None)
        if img is not None and ann is not None:
            return img, ann
    raise FileNotFoundError(f"no images/annotations or img/ann folder in {root}")


def image_path(image_dir, name):
    """Path of image `name` (stem, e.g. Cars12) whatever its extension is."""
    for ext in IMG_EXT:
        p = Path(image_dir) / f"{name}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"{name} not found in {image_dir}")


def annotation_path(ann_dir, name):
    """Path of the annotation of `name`: Cars12.xml or Cars12.png.json."""
    for suffix in (".xml", ".png.json", ".jpg.json", ".jpeg.json", ".json"):
        p = Path(ann_dir) / f"{name}{suffix}"
        if p.exists():
            return p
    raise FileNotFoundError(f"annotation of {name} not found in {ann_dir}")


def duplicate_groups(image_dir, names=None, thr=0.95, size=32):
    """Group images that are copies of the same photo.

    Each image is loaded with load_image, shrunk to size x size (INTER_AREA) and
    normalised to zero mean, unit std; two images are copies when the correlation of
    these thumbnails exceeds thr. Groups are the connected sets (union-find).
    Returns a list of sorted name lists, one per group (singletons included).
    """
    if names is None:
        names = sorted(p.stem for p in Path(image_dir).iterdir()
                       if p.suffix.lower() in IMG_EXT)
    x = np.stack([cv2.resize(load_image(image_path(image_dir, n))[0], (size, size),
                             interpolation=cv2.INTER_AREA).astype(np.float64).ravel()
                  for n in names])
    x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)
    corr = x @ x.T / x.shape[1]
    parent = list(range(len(names)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.nonzero(np.triu(corr, 1) > thr)):
        parent[root(i)] = root(j)
    groups = {}
    for i, n in enumerate(names):
        groups.setdefault(root(i), []).append(n)
    return sorted(sorted(g) for g in groups.values())


def make_split(image_dir, out_dir, test_frac=0.30, seed=42, groups=None):
    """Shuffle with a fixed seed and write dev.txt / test.txt.

    With `groups` (from duplicate_groups) whole groups are shuffled and assigned, so
    copies of one photo never end up in both dev and test; groups are added to test
    until it holds round(test_frac * n) images (or the next group would overshoot).
    """
    names = sorted(p.stem for p in Path(image_dir).iterdir()
                   if p.suffix.lower() in IMG_EXT)
    if groups is None:
        groups = [[n] for n in names]
    groups = [sorted(g) for g in sorted(groups)]
    random.Random(seed).shuffle(groups)
    n_test = round(len(names) * test_frac)
    test, dev = [], []
    for g in groups:
        if len(test) + len(g) <= n_test:
            test += g
        else:
            dev += g
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "test.txt").write_text("\n".join(sorted(test)))
    (out / "dev.txt").write_text("\n".join(sorted(dev)))
    return sorted(dev), sorted(test)


def read_split(split_dir, split):
    """Read the names in dev.txt or test.txt."""
    text = (Path(split_dir) / f"{split}.txt").read_text()
    return [n for n in text.split("\n") if n]


def degrade(gray, kind, level, seed):
    """Add known noise to a clean uint8 image. Same seed -> same noise."""
    rng = np.random.default_rng(seed)
    img = gray.astype(np.float64)
    if kind == "gaussian":  # level = sigma in gray levels
        img = img + rng.normal(0, level, img.shape)
    elif kind == "salt_pepper":  # level = fraction of corrupted pixels
        u = rng.random(img.shape)
        img[u < level / 2] = 0
        img[u > 1 - level / 2] = 255
    elif kind == "speckle":  # level = variance of multiplicative noise
        img = img + img * rng.normal(0, np.sqrt(level), img.shape)
    elif kind == "poisson":  # level = photons per gray level
        img = rng.poisson(img * level) / level
    else:
        raise ValueError(kind)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def downsample(gray, k):
    """Nearest-neighbour downsampling by slicing (factor k)."""
    return gray[::k, ::k]


def quantize(gray, levels):
    """Reduce to `levels` gray levels (levels divides 256)."""
    step = 256 // levels
    return ((gray // step) * step).astype(np.uint8)
