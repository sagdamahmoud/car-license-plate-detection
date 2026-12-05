"""Binary morphology, labelling and object boxes (more operations in Week 12)."""
from collections import deque

import cv2
import numpy as np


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
