"""blur_calibration.py: calibration of the blur level of the realistic degradation (Section III-B, note of Supplementary Table S35).
Training split of the LSU dataset only. High-frequency share = share of spectral power above half the Nyquist frequency,
median over 192x192 grayscale patches. Part 1 compares native images with lower-altitude images bicubically downsampled
to the same scale. Part 2 finds the Gaussian blur (in LR pixels) that matches the native share."""
import csv, os, random
from pathlib import Path
import numpy as np, cv2
from PIL import Image

ROOT = Path(os.environ.get('TTSR_LSU_ROOT', 'TTSR_LSU_ROOT-not-set'))
rows = list(csv.DictReader(open(ROOT / 'meta/splits/final_split_all_groups.csv', encoding='utf-8')))

def imgs(group, n=12):
    ids = [r['image_id'] for r in rows if r['group'] == group and r['split'] == 'train']
    return [ROOT / 'data' / group / 'Images' / f'{i}.jpg' for i in random.sample(ids, min(n, len(ids)))]

def patches(paths, down=1, k=20, P=192):
    out = []
    for p in paths:
        im = Image.open(p).convert('L')
        if down > 1:
            im = im.resize((im.width // down, im.height // down), Image.BICUBIC)
        a = np.asarray(im, np.float32)
        for _ in range(k):
            y = random.randrange(0, a.shape[0] - P); x = random.randrange(0, a.shape[1] - P)
            out.append(a[y:y + P, x:x + P])
    return out

def hf_share(a):
    F = np.abs(np.fft.fftshift(np.fft.fft2(a - a.mean()))) ** 2
    n = a.shape[0]; yy, xx = np.mgrid[:n, :n] - n // 2; r = np.hypot(yy, xx) / (n // 2)
    return F[(r > 0.5) & (r <= 1)].sum() / F[r <= 1].sum()

def hf(ps):
    return float(np.median([hf_share(a) for a in ps]))

random.seed(0)
print('Part 1: native versus downsampled')
for real, src, s in [('uav_30_Meter', 'uav_10_Meter', 3), ('uav_20_Meter', 'uav_10_Meter', 2), ('uav_30_Meter', 'uav_15_Meter', 2)]:
    a = hf(patches(imgs(real))); b = hf(patches(imgs(src), s))
    print(f'  {real} native {a:.4f}   {src} downsampled by {s} {b:.4f}   ratio {100 * a / b:.0f}%')

random.seed(1)
print('Part 2: blur that matches the native share')
for src, s, target in [('uav_10_Meter', 3, 'uav_30_Meter'), ('uav_10_Meter', 2, 'uav_20_Meter'), ('uav_6_Meter', 3, 'uav_20_Meter')]:
    ps = patches(imgs(src), s, k=10)
    tgt = hf(patches(imgs(target), 1, k=10))
    vals = [(sg, hf([cv2.GaussianBlur(a, (0, 0), sg) if sg else a for a in ps])) for sg in [0, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5]]
    match = next(s0 + (s1 - s0) * (v0 - tgt) / (v0 - v1) for (s0, v0), (s1, v1) in zip(vals, vals[1:]) if v0 >= tgt >= v1)
    print(f'  {src} downsampled by {s} against {target} native {tgt:.4f}: ' + ', '.join(f'sigma {sg} {v:.4f}' for sg, v in vals) + f'   matching sigma {match:.2f}')
