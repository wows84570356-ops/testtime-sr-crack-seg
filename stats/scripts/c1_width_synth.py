"""c1_width_synth.py — synthetic validation of the width estimator w_hat = 2*d - 1
(d = Euclidean distance transform at skeleton points), exactly as used in the evaluation code
(skimage skeletonize on the binary mask, scipy distance_transform_edt), for straight lines of known width
1..12 px, orientations 0..90 deg, and two rasterizations:
  binary : pixel centre within w/2 of the centreline
  aa     : 8x supersampled coverage (anti-aliased), then thresholded at 0.5 (the pipeline binarises masks at >127)
Sub-pixel centreline offsets {0, 0.25, 0.5} px are averaged.  Skeleton points within 15 px of the segment ends are excluded.
Writes out/c1_width_synth.json and .md.  Requires scikit-image.
"""
import os
RESULTS_ROOT = os.environ.get('TTSR_RESULTS_ROOT', 'TTSR_RESULTS_ROOT-not-set')
PAPER_SRC = os.environ.get('TTSR_PAPER_SRC', 'TTSR_PAPER_SRC-not-set')
import json, os
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'supplementary'); os.makedirs(OUT, exist_ok=True)
N, L = 320, 200
WIDTHS = list(range(1, 13)); ANGLES = [0, 15, 30, 45, 60, 75, 90]; OFFS = [0.0, 0.25, 0.5]

def seg_dist(yy, xx, cy, cx, th, half):
    """distance from points (yy, xx) to the segment centred at (cy, cx), direction th, half-length half; plus axial coord."""
    u = np.array([np.cos(th), np.sin(th)]); v = np.array([-np.sin(th), np.cos(th)])
    dy, dx = yy - cy, xx - cx
    t = dx * u[0] + dy * u[1]; n = dx * v[0] + dy * v[1]
    tc = np.clip(t, -half, half)
    return np.hypot(dx - tc * u[0], dy - tc * u[1]), t

def raster(w, ang, off, aa):
    th = np.deg2rad(ang); cy = N / 2 + off * np.cos(th); cx = N / 2 + off * np.sin(th)
    if not aa:
        yy, xx = np.mgrid[0:N, 0:N]
        d, _ = seg_dist(yy, xx, cy, cx, th, L / 2)
        return d <= w / 2
    ss = 8
    yy, xx = np.mgrid[0:N * ss, 0:N * ss]
    yy = (yy + 0.5) / ss - 0.5; xx = (xx + 0.5) / ss - 0.5
    d, _ = seg_dist(yy, xx, cy, cx, th, L / 2)
    cov = (d <= w / 2).reshape(N, ss, N, ss).mean((1, 3))
    return cov > 0.5

def estimate(mask, ang, off):
    sk = skeletonize(mask)
    dt = ndi.distance_transform_edt(mask)
    yy, xx = np.nonzero(sk)
    th = np.deg2rad(ang); cy = N / 2 + off * np.cos(th); cx = N / 2 + off * np.sin(th)
    _, t = seg_dist(yy.astype(float), xx.astype(float), cy, cx, th, L / 2)
    keep = np.abs(t) < L / 2 - 15
    w_hat = 2 * dt[yy[keep], xx[keep]] - 1
    return w_hat

def main():
    R = {}
    for mode in ('binary', 'aa'):
        R[mode] = {}
        for w in WIDTHS:
            R[mode][w] = {}
            for ang in ANGLES:
                med, mean, n = [], [], 0
                for off in OFFS:
                    wh = estimate(raster(w, ang, off, mode == 'aa'), ang, off)
                    med.append(np.median(wh) - w); mean.append(wh.mean() - w); n += len(wh)
                R[mode][w][ang] = dict(bias_median=float(np.mean(med)), bias_mean=float(np.mean(mean)), n_pts=int(n))
                print(mode, w, ang, round(np.mean(med), 2), round(np.mean(mean), 2), flush=True)
    json.dump(R, open(os.path.join(OUT, 'c1_width_synth.json'), 'w'), indent=1)
    L_ = ['# C1(b) synthetic validation of w_hat = 2d - 1 (bias = estimate - true width, HR px; mean over offsets 0/0.25/0.5 px)\n']
    for mode in ('binary', 'aa'):
        L_.append(f'\n## {mode} rasterization — mean bias\n')
        L_.append('| true w | ' + ' | '.join(f'{a} deg' for a in ANGLES) + ' | max abs |\n|---|' + '---|' * (len(ANGLES) + 1))
        for w in WIDTHS:
            vals = [R[mode][w][a]['bias_mean'] for a in ANGLES]
            L_.append(f'| {w} | ' + ' | '.join(f'{v:+.2f}' for v in vals) + f' | {max(abs(v) for v in vals):.2f} |')
        L_.append(f'\n## {mode} rasterization — median bias\n')
        L_.append('| true w | ' + ' | '.join(f'{a} deg' for a in ANGLES) + ' |\n|---|' + '---|' * len(ANGLES))
        for w in WIDTHS:
            L_.append(f'| {w} | ' + ' | '.join(f"{R[mode][w][a]['bias_median']:+.2f}" for a in ANGLES) + ' |')
    open(os.path.join(OUT, 'c1_width_synth.md'), 'w', encoding='utf-8').write('\n'.join(L_))
    print('->', OUT)

if __name__ == '__main__':
    main()
