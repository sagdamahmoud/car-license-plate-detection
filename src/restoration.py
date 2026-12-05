"""Restoration filters: mean-type and order-statistic (NumPy). Border: reflect,
except the median which uses 'edge' like cv2.medianBlur."""
import numpy as np


def _stack(img, size, mode="reflect"):
    """(size*size, H, W) float stack of shifted copies of the padded image."""
    r = size // 2
    p = np.pad(img.astype(np.float64), r, mode=mode)
    h, w = img.shape
    return np.stack([p[i:i + h, j:j + w] for i in range(size) for j in range(size)])


def _u8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def arithmetic_mean(img, size=3):
    """Mean of the window."""
    return _u8(_stack(img, size).mean(axis=0))


def geometric_mean(img, size=3):
    """(prod x)^(1/n), computed with logs; zeros are lifted to 1."""
    s = np.maximum(_stack(img, size), 1.0)
    return _u8(np.exp(np.log(s).mean(axis=0)))


def harmonic_mean(img, size=3):
    """n / sum(1/x); good for salt noise, fails for pepper (zeros lifted to 1)."""
    s = np.maximum(_stack(img, size), 1.0)
    return _u8(s.shape[0] / (1.0 / s).sum(axis=0))


def contraharmonic_mean(img, size=3, q=1.5):
    """sum x^(Q+1) / sum x^Q. Q>0 removes pepper, Q<0 removes salt."""
    s = np.maximum(_stack(img, size), 1.0)
    return _u8((s ** (q + 1)).sum(axis=0) / (s ** q).sum(axis=0))


def median_filter(img, size=3):
    """Median filter; edge padding = cv2.medianBlur's BORDER_REPLICATE."""
    return np.median(_stack(img, size, "edge"), axis=0).astype(img.dtype)


def max_filter(img, size=3):
    """Window maximum (removes pepper)."""
    return _u8(_stack(img, size).max(axis=0))


def min_filter(img, size=3):
    """Window minimum (removes salt)."""
    return _u8(_stack(img, size).min(axis=0))


def midpoint_filter(img, size=3):
    """(max + min) / 2."""
    s = _stack(img, size)
    return _u8((s.max(axis=0) + s.min(axis=0)) / 2.0)


def alpha_trimmed_mean(img, size=3, d=2):
    """Drop the d/2 lowest and d/2 highest values, average the rest."""
    s = np.sort(_stack(img, size), axis=0)
    h = d // 2
    return _u8(s[h:s.shape[0] - h].mean(axis=0))


FILTERS = {
    "arithmetic": arithmetic_mean, "geometric": geometric_mean,
    "harmonic": harmonic_mean, "contraharmonic": contraharmonic_mean,
    "median": median_filter, "max": max_filter, "min": min_filter,
    "midpoint": midpoint_filter, "alpha_trimmed": alpha_trimmed_mean,
}
