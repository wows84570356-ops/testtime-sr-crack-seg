"""Spectrum-matching control (Supplementary Table S30).

match_spectrum(src, ref) scales the amplitude of `src` in 48 radial frequency bands to the mean amplitude of `ref`
in the same bands, per RGB channel, with the phase of `src` unchanged and the DC component untouched.  The result is
rounded and clipped to 8 bits, after which the match is approximate in the highest bands.

"bicubic with SR amplitude" = match_spectrum(bicubic_image, sr_image)
"SR with bicubic amplitude" = match_spectrum(sr_image, bicubic_image)

Both inputs are then segmented by the HR-trained U-Net exactly like any other input (see infer_eval.py).
Pure numpy; no model code is needed.
"""
import numpy as np

NRING = 48


def radial_index(h, w):
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2) / np.sqrt(0.5)
    return np.minimum((r * NRING).astype(int), NRING - 1)


def match_spectrum(src, ref):
    """src, ref: uint8 RGB arrays of the same size.  Returns uint8 RGB."""
    h, w = src.shape[:2]
    idx = radial_index(h, w)
    out = np.empty_like(src, dtype=np.float64)
    for c in range(3):
        Fs = np.fft.fft2(src[..., c].astype(np.float64))
        Fr = np.fft.fft2(ref[..., c].astype(np.float64))
        As = np.bincount(idx.ravel(), np.abs(Fs).ravel(), NRING)
        Ar = np.bincount(idx.ravel(), np.abs(Fr).ravel(), NRING)
        g = np.where(As > 0, Ar / np.maximum(As, 1e-12), 1.0)
        G = g[idx]
        G[0, 0] = 1.0
        out[..., c] = np.real(np.fft.ifft2(Fs * G))
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)
    b = rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)
    m = match_spectrum(a, b)
    idx = radial_index(96, 96)
    Am = np.bincount(idx.ravel(), np.abs(np.fft.fft2(m[..., 0].astype(float))).ravel(), NRING)
    Ab = np.bincount(idx.ravel(), np.abs(np.fft.fft2(b[..., 0].astype(float))).ravel(), NRING)
    print('self-test: median relative band error after 8-bit rounding', float(np.median(np.abs(Am[1:] - Ab[1:]) / Ab[1:])))
