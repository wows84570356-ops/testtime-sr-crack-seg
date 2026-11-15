"""Single-factor and unseen degradations of the LR image (Supplementary Table S35).

degrade(lr, cond, seed) applies one degradation to an LR uint8 RGB image.  Condition names and parameters are those of
the paper (all applied to the LR image before upsampling):
  clean                  no change
  blur0.3 .. blur1.2     Gaussian blur, sigma in LR pixels (0.3, 0.6, 0.9, 1.2)
  noise2 / noise5 / noise10   Gaussian noise, sigma in gray levels (of 255)
  jpeg95 / jpeg85 / jpeg70 / jpeg50   JPEG compression at the given quality (PIL)
  motion5                linear motion blur of length 5 LR pixels, random direction (uniform in [0, 180) degrees)
  defocus1.5             disk blur of radius 1.5 LR pixels
  poisson5               Poisson noise at a photon scale of 5 (about 5 gray levels of standard deviation at mid-gray)
  gamma0.6 / gamma1.6    brightness gamma
Random quantities (noise, motion direction) are drawn from numpy.random.default_rng(seed); in the paper the seed was
derived from the image name so that every input method received the same degraded LR image.

The combined "realistic" degradation of the main text (blur sigma 0.6 LR px, then Gaussian noise sigma 2/255, then JPEG
quality 85) is realistic_degradation(lr, seed).
Requires numpy, opencv-python and Pillow.
"""
import io

import numpy as np

CONDITIONS = (['clean'] + [f'blur{v}' for v in ('0.3', '0.6', '0.9', '1.2')] + [f'noise{v}' for v in (2, 5, 10)]
              + [f'jpeg{v}' for v in (95, 85, 70, 50)] + ['motion5', 'defocus1.5', 'poisson5', 'gamma0.6', 'gamma1.6'])


def degrade(lr, cond, seed):
    import cv2
    from PIL import Image
    rng = np.random.default_rng(seed)
    a = lr.astype(np.float32)
    if cond == 'clean':
        return lr
    if cond.startswith('blur'):
        a = cv2.GaussianBlur(a, (0, 0), float(cond[4:]))
    elif cond.startswith('noise'):
        a = a + rng.normal(0, float(cond[5:]), a.shape)
    elif cond.startswith('jpeg'):
        buf = io.BytesIO()
        Image.fromarray(lr).save(buf, 'JPEG', quality=int(cond[4:]))
        return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert('RGB'))
    elif cond == 'motion5':
        k = np.zeros((5, 5), np.float32)
        k[2, :] = 1
        M = cv2.getRotationMatrix2D((2, 2), float(rng.uniform(0, 180)), 1.0)
        k = cv2.warpAffine(k, M, (5, 5))
        k /= k.sum()
        a = cv2.filter2D(a, -1, k, borderType=cv2.BORDER_REFLECT)
    elif cond == 'defocus1.5':
        y, x = np.mgrid[-2:3, -2:3]
        k = (x ** 2 + y ** 2 <= 1.5 ** 2).astype(np.float32)
        k /= k.sum()
        a = cv2.filter2D(a, -1, k, borderType=cv2.BORDER_REFLECT)
    elif cond == 'poisson5':
        a = rng.poisson(np.clip(a, 0, 255) / 5.0).astype(np.float32) * 5.0
    elif cond.startswith('gamma'):
        a = 255.0 * (np.clip(a, 0, 255) / 255.0) ** float(cond[5:])
    else:
        raise KeyError(cond)
    return np.clip(np.round(a), 0, 255).astype(np.uint8)


def realistic_degradation(lr, seed, sigma_blur=0.6, sigma_noise=2.0, jpeg_quality=85):
    """The fixed degradation of the main experiments: blur -> noise -> JPEG, all on the LR image."""
    import cv2
    from PIL import Image
    rng = np.random.default_rng(seed)
    a = cv2.GaussianBlur(lr.astype(np.float32), (0, 0), sigma_blur)
    a = np.clip(np.round(a + rng.normal(0, sigma_noise, a.shape)), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, 'JPEG', quality=jpeg_quality)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert('RGB'))


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    lr = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    for c in CONDITIONS:
        d = degrade(lr, c, 1)
        assert d.shape == lr.shape and d.dtype == np.uint8, c
    print('self-test ok:', len(CONDITIONS), 'conditions')
