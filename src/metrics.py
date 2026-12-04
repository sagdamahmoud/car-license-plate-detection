"""Metrics written once and used everywhere: MSE, PSNR, box IoU, mask IoU."""
import numpy as np


def mse(a, b):
    """Mean squared error between two images of the same shape."""
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr(a, b, peak=255.0):
    """PSNR in dB = 10 log10(peak^2 / MSE); inf when the images are equal."""
    m = mse(a, b)
    return float("inf") if m == 0 else float(10 * np.log10(peak ** 2 / m))


def box_iou(p, g):
    """IoU of two boxes (x1, y1, x2, y2); x2 / y2 exclusive."""
    ix = max(0, min(p[2], g[2]) - max(p[0], g[0]))
    iy = max(0, min(p[3], g[3]) - max(p[1], g[1]))
    inter = ix * iy
    union = (p[2] - p[0]) * (p[3] - p[1]) + (g[2] - g[0]) * (g[3] - g[1]) - inter
    return inter / union if union > 0 else 0.0


def image_iou(pred_box, gt_boxes):
    """Primary metric for one image: best IoU with any GT plate; None -> 0."""
    if pred_box is None or not gt_boxes:
        return 0.0
    return max(box_iou(pred_box, g) for g in gt_boxes)


def mask_iou(a, b):
    """IoU of two binary masks |A and B| / |A or B|."""
    a, b = a.astype(bool), b.astype(bool)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0
