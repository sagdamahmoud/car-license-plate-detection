"""DFT, centred spectrum and frequency-domain filters."""
import numpy as np


def spectrum(img):
    """Centred log-magnitude spectrum log(1 + |F|)."""
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))))


def distance_grid(shape):
    """D(u, v) = distance from the centre of the centred spectrum."""
    m, n = shape
    u = np.arange(m) - m // 2
    v = np.arange(n) - n // 2
    return np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)


def ideal_lowpass(shape, d0):
    """1 inside radius d0, 0 outside (rings)."""
    return (distance_grid(shape) <= d0).astype(np.float64)


def butterworth_lowpass(shape, d0, n=2):
    """1 / (1 + (D/d0)^(2n))."""
    return 1.0 / (1.0 + (distance_grid(shape) / d0) ** (2 * n))


def gaussian_lowpass(shape, d0):
    """exp(-D^2 / (2 d0^2)); no ringing."""
    return np.exp(-(distance_grid(shape) ** 2) / (2.0 * d0 ** 2))


def make_filter(kind, shape, d0, n=2, highpass=False):
    """Build H for kind in {ideal, butterworth, gaussian}; high-pass = 1 - low."""
    lp = {"ideal": lambda: ideal_lowpass(shape, d0),
          "butterworth": lambda: butterworth_lowpass(shape, d0, n),
          "gaussian": lambda: gaussian_lowpass(shape, d0)}[kind]()
    return 1.0 - lp if highpass else lp


def apply_filter(img, kind, d0, n=2, highpass=False):
    """Zero-pad to 2M x 2N, filter, inverse DFT, crop back. Returns float64."""
    m, n_ = img.shape
    padded = np.zeros((2 * m, 2 * n_))
    padded[:m, :n_] = img
    h = make_filter(kind, padded.shape, d0, n, highpass)
    f = np.fft.fftshift(np.fft.fft2(padded))
    out = np.real(np.fft.ifft2(np.fft.ifftshift(f * h)))
    return out[:m, :n_]


def lowpass_u8(img, kind="gaussian", d0_frac=0.10, n=2):
    """Low-pass an image; d0 = d0_frac * padded width. uint8 -> uint8."""
    d0 = d0_frac * 2 * img.shape[1]
    return np.clip(np.round(apply_filter(img, kind, d0, n)), 0, 255).astype(np.uint8)
