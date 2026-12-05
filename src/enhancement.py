"""Point operations, histograms and spatial filters (NumPy first)."""
import numpy as np


def _u8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def negative(gray):
    """s = 255 - r. uint8 -> uint8."""
    return (255 - gray.astype(np.int16)).astype(np.uint8)


def log_transform(gray):
    """s = c log(1 + r), c = 255 / log(256). Expands dark values."""
    c = 255.0 / np.log(256.0)
    return _u8(c * np.log1p(gray.astype(np.float64)))


def gamma_transform(gray, gamma):
    """s = 255 (r/255)^gamma. gamma < 1 brightens, gamma > 1 darkens."""
    return _u8(255.0 * (gray.astype(np.float64) / 255.0) ** gamma)


def contrast_stretch(gray, low_pct=1, high_pct=99):
    """Linear stretch between two percentiles to 0..255."""
    lo, hi = np.percentile(gray, [low_pct, high_pct])
    if hi <= lo:
        return gray.copy()
    return _u8((gray.astype(np.float64) - lo) * 255.0 / (hi - lo))


def hist_equalize(gray):
    """Histogram equalization of a uint8 image (same LUT rule as OpenCV)."""
    hist = np.bincount(gray.ravel(), minlength=256)
    cdf = hist.cumsum()
    cdf_min = cdf[np.nonzero(cdf)[0][0]]
    total = gray.size
    if total == cdf_min:
        return gray.copy()
    lut = np.round((cdf - cdf_min) * 255.0 / (total - cdf_min))
    return np.clip(lut, 0, 255).astype(np.uint8)[gray]


def conv2d(img, kernel, pad_mode="reflect"):
    """Correlation like cv2.filter2D. 'reflect' in NumPy = BORDER_REFLECT_101."""
    k = np.asarray(kernel, dtype=np.float64)
    kh, kw = k.shape
    p = np.pad(img.astype(np.float64), ((kh // 2,), (kw // 2,)), mode=pad_mode)
    out = np.zeros(img.shape, dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            out += k[i, j] * p[i:i + img.shape[0], j:j + img.shape[1]]
    return out


def mean_kernel(size):
    """size x size box filter, sums to 1."""
    return np.full((size, size), 1.0 / size ** 2)


# OpenCV does not sample a Gaussian when sigma <= 0 and size <= 7: it uses these fixed
# (binomial-like) 1-D kernels. We copy the rule so that both give the same image.
_CV_SMALL_GAUSS = {1: [1.0], 3: [0.25, 0.5, 0.25],
                   5: [0.0625, 0.25, 0.375, 0.25, 0.0625],
                   7: [0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125]}


def gaussian_kernel(size, sigma=None):
    """Normalised 2-D Gaussian (outer product of a 1-D kernel).

    sigma None or <= 0 follows OpenCV: the fixed tables above for size <= 7, else
    sigma = 0.3 ((size - 1) / 2 - 1) + 0.8.
    """
    if (sigma is None or sigma <= 0) and size in _CV_SMALL_GAUSS:
        g = np.array(_CV_SMALL_GAUSS[size])
        return np.outer(g, g)
    if sigma is None or sigma <= 0:
        sigma = 0.3 * ((size - 1) * 0.5 - 1) + 0.8
    x = np.arange(size) - size // 2
    g = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    g /= g.sum()
    return np.outer(g, g)


def mean_smooth(gray, size=3):
    """Mean smoothing. uint8 -> uint8."""
    return _u8(conv2d(gray, mean_kernel(size)))


def gaussian_smooth(gray, size=5, sigma=None):
    """Gaussian smoothing. uint8 -> uint8."""
    return _u8(conv2d(gray, gaussian_kernel(size, sigma)))


LAPLACIAN = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)


def laplacian_sharpen(gray, c=1.0):
    """g = f - c * Laplacian(f) (centre of the kernel is negative)."""
    return _u8(gray.astype(np.float64) - c * conv2d(gray, LAPLACIAN))


def gradient_sharpen(gray, alpha=0.5):
    """g = f + alpha * |grad f| using Sobel magnitude."""
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    mag = np.hypot(conv2d(gray, kx), conv2d(gray, kx.T))
    return _u8(gray.astype(np.float64) + alpha * mag)
