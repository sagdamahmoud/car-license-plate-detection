import numpy as np

from src import frequency as f

IMG = np.random.default_rng(0).integers(0, 256, (32, 48)).astype(np.float64)


def test_inverse_dft_returns_image():
    back = np.real(np.fft.ifft2(np.fft.ifftshift(np.fft.fftshift(np.fft.fft2(IMG)))))
    assert np.abs(back - IMG).max() < 1e-9


def test_filter_values():
    shape = (16, 16)
    assert f.ideal_lowpass(shape, 4)[8, 8] == 1
    assert abs(f.butterworth_lowpass(shape, 4)[8, 12] - 0.5) < 1e-12  # D = d0
    assert abs(f.gaussian_lowpass(shape, 4)[8, 12] - np.exp(-0.5)) < 1e-12
    hp = f.make_filter("gaussian", shape, 4, highpass=True)
    assert np.allclose(hp + f.gaussian_lowpass(shape, 4), 1)


def test_lowpass_smooths_and_keeps_shape():
    out = f.apply_filter(IMG, "gaussian", 20)
    assert out.shape == IMG.shape and out.std() < IMG.std()


def test_huge_d0_is_identity():
    assert np.abs(f.apply_filter(IMG, "ideal", 1e6) - IMG).max() < 1e-9
