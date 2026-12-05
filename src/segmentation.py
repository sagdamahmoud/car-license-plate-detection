"""Thresholding (NumPy). Edge detectors follow with Pipelines A, B, C."""
import numpy as np


def otsu_threshold(gray):
    """Otsu threshold t (foreground = gray > t)."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega))
    return int(np.nanargmax(sigma_b))


def threshold_binary(gray, t):
    """uint8 {0,255}: 255 where gray > t."""
    return np.where(gray > t, 255, 0).astype(np.uint8)
