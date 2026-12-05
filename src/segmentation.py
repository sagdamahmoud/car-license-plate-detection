"""Edge detection, thresholding, edge linking and Hough (NumPy + OpenCV)."""
import cv2
import numpy as np

from src.enhancement import conv2d

SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = SOBEL_X.T
PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
PREWITT_Y = PREWITT_X.T


def sobel_x(img):
    """Gx (correlation, like cv2.Sobel). Responds to VERTICAL edges. float64."""
    return conv2d(img, SOBEL_X)


def sobel_y(img):
    """Gy. Responds to HORIZONTAL edges. float64."""
    return conv2d(img, SOBEL_Y)


def sobel_mag(img):
    """sqrt(Gx^2 + Gy^2). float64."""
    return np.hypot(sobel_x(img), sobel_y(img))


def prewitt_mag(img):
    """Prewitt gradient magnitude. float64."""
    return np.hypot(conv2d(img, PREWITT_X), conv2d(img, PREWITT_Y))


def roberts_mag(img):
    """Roberts cross magnitude (2x2 diagonal differences, edge padding)."""
    p = np.pad(img.astype(np.float64), ((0, 1), (0, 1)), mode="edge")
    g1 = p[:-1, :-1] - p[1:, 1:]
    g2 = p[:-1, 1:] - p[1:, :-1]
    return np.hypot(g1, g2)


def laplacian(img):
    """4-neighbour Laplacian. float64."""
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
    return conv2d(img, k)


def log_kernel(size, sigma):
    """Laplacian of Gaussian kernel, forced to sum to zero."""
    x = np.arange(size) - size // 2
    xx, yy = np.meshgrid(x, x)
    r2 = xx ** 2 + yy ** 2
    k = (r2 - 2 * sigma ** 2) / sigma ** 4 * np.exp(-r2 / (2 * sigma ** 2))
    return k - k.mean()


def log_response(img, size=9, sigma=1.4):
    """|LoG| response. float64."""
    return np.abs(conv2d(img, log_kernel(size, sigma)))


def to_uint8(x):
    """Scale a non-negative float map to uint8 0..255 by its maximum."""
    x = np.abs(x)
    return np.uint8(np.round(255 * x / max(x.max(), 1e-9)))


def otsu_threshold(gray):
    """Otsu threshold t (foreground = gray > t).

    A constant image has no between-class variance; OpenCV then returns 0, and so
    do we (instead of failing on an all-NaN array).
    """
    if gray.min() == gray.max():
        return 0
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


def adaptive_threshold(gray, method="gaussian", block=31, c=-5):
    """Local threshold (OpenCV); negative c keeps pixels above local mean + |c|."""
    m = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if method == "gaussian" \
        else cv2.ADAPTIVE_THRESH_MEAN_C
    return cv2.adaptiveThreshold(gray, 255, m, cv2.THRESH_BINARY, block, c)


def link_rows(binary, max_gap):
    """Edge linking: in every row fill gaps of at most max_gap pixels."""
    out = binary.copy()
    for y in range(binary.shape[0]):
        idx = np.flatnonzero(binary[y])
        if idx.size < 2:
            continue
        gaps = np.diff(idx)
        for a, g in zip(idx[:-1][(gaps > 1) & (gaps <= max_gap + 1)],
                        gaps[(gaps > 1) & (gaps <= max_gap + 1)]):
            out[y, a:a + g] = 255
    return out


def hough_lines(binary, min_len=40, max_gap=5, threshold=40):
    """Probabilistic Hough transform; returns a list of (x1, y1, x2, y2) segments.

    binary: uint8 {0, 255}. Each edge pixel votes for every line rho = x cos(theta) +
    y sin(theta) through it (1 px x 1 degree accumulator); OpenCV's probabilistic
    version keeps segments of at least min_len px with gaps of at most max_gap px.
    """
    lines = cv2.HoughLinesP(binary, 1, np.pi / 180, threshold,
                            minLineLength=min_len, maxLineGap=max_gap)
    if lines is None:
        return []
    return [tuple(int(v) for v in ln) for ln in lines.reshape(-1, 4)]


def remove_long_lines(binary, min_len, max_gap=3, thickness=3):
    """Erase every straight segment of at least min_len px (ablation A7).

    A plate character stroke is at most ~0.6 x plate height, while poles, pillars and
    door edges are long; the segments found by hough_lines are drawn in black.
    """
    out = binary.copy()
    for x1, y1, x2, y2 in hough_lines(binary, min_len, max_gap, max(min_len // 2, 1)):
        cv2.line(out, (x1, y1), (x2, y2), 0, thickness)
    return out
