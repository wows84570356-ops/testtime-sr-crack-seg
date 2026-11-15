"""Shared loaders and statistics for the LSU (UAV) analysis.

All inputs are the CSV files in ../data (per test image, per segmenter seed, per input). Region-level counts were summed
per image before release; every statistic below is a sum of counts over images, so it equals the region-level result.
"""
import csv
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'

ARMS = ['native', 'bic2', 'sir2', 'ldm2', 'bic3', 'sir3', 'ldm3']
ARM_OF = {('native', 1): 'native', ('bicubic', 2): 'bic2', ('swinir_s', 2): 'sir2', ('dmnet', 2): 'ldm2',
          ('bicubic', 3): 'bic3', ('swinir_s', 3): 'sir3', ('dmnet', 3): 'ldm3',
          ('swinir_s_ft', 2): 'ftsi2', ('dmnet_ft', 2): 'ftdm2', ('swinir_s_ft', 3): 'ftsi3', ('dmnet_ft', 3): 'ftdm3'}
A = {a: i for i, a in enumerate(ARMS)}
ALTS = [15, 20, 25, 30, 35, 40, 45, 50, 75, 100]
BANDS = {'15 m': [15], '20–25 m': [20, 25], '15–25 m': [15, 20, 25], '30–40 m': [30, 35, 40], '45 m': [45], '≥50 m': [50, 75, 100]}
SEL = {f'{a} m': [a] for a in ALTS} | BANDS
THR = [round(0.1 * i, 1) for i in range(1, 10)]
CFG = [f'{r}|{a}|0' for r in ('any', 'px10', 'frac10') for a in (0, 25, 50, 100, 200)] + ['any|50|1', 'any|200|1']
CODE = {'A': 'any', 'P': 'px10', 'F': 'frac10'}
BASE = CFG.index('any|50|0')
COUNT_COLS = ['gt_components', 'gt_detected', 'pred_components', 'pred_true']


def read(name):
    with open(DATA / name, encoding='utf-8', newline='') as fh:
        return list(csv.DictReader(fh))


def load():
    """Returns a dict with image metadata and count arrays indexed [image, arm, seed, ...]."""
    meta = read('test_images.csv')
    images = [r['image_id'] for r in meta]
    ix = {m: k for k, m in enumerate(images)}
    n = len(images)
    D = dict(images=images, alt=np.array([int(r['altitude_m']) for r in meta]), run=[r['run_id'] for r in meta],
             n_regions=np.array([int(r['n_regions']) for r in meta]),
             M=np.zeros((n, 7, 3, len(CFG), 4), np.int64), P=np.zeros((n, 7, 3, 9, 4), np.int64), K=np.zeros((n, 7, 3, 3), np.int64))
    for r in read('counts_component.csv'):
        arm = ARM_OF[(r['input'], int(r['scale']))]
        if arm not in A:
            continue
        D['K'][ix[r['image_id']], A[arm], int(r['seed'])] = [int(r[c]) for c in ('skeleton_points', 'skeleton_within_2px', 'skeleton_within_5px')]
    for r in read('counts_matching.csv'):
        c = f"{CODE[r['config'][0]]}|{r['min_pred_area_px']}|{r['area_filter_before_recall']}"
        D['M'][ix[r['image_id']], A[ARM_OF[(r['input'], int(r['scale']))]], int(r['seed']), CFG.index(c)] = [int(r[k]) for k in COUNT_COLS]
    for r in read('counts_threshold.csv'):
        D['P'][ix[r['image_id']], A[ARM_OF[(r['input'], int(r['scale']))]], int(r['seed']), THR.index(float(r['threshold']))] = [int(r[k]) for k in COUNT_COLS]
    return D


def rp(C):
    """C [..., 4] summed counts (gt, gt_detected, pred, pred_true) -> component recall, precision (%)."""
    return 100 * C[..., 1] / np.maximum(C[..., 0], 1), 100 * C[..., 3] / np.maximum(C[..., 2], 1)


def deltas(C, sc, sr):
    """C [7 arms, 3 seeds, 4] -> per-seed dR, dP (SR minus bicubic at scale sc, paired within seed)."""
    R, P = rp(C)
    b, s = A[f'bic{sc}'], A[f'{sr}{sc}']
    return R[s] - R[b], P[s] - P[b]


def verdict(dR, dP):
    """Decision rule: mean dR larger than its seed SD (and positive) and mean dP >= -2 points."""
    return bool(dR.mean() > dR.std(ddof=1) and dR.mean() > 0 and dP.mean() >= -2)


def unit_sums(X, sel, unit):
    """X [n_images, ...]; returns [n_units, ...] sums over the images of each unit inside sel (units sorted by name)."""
    idx = np.where(sel)[0]
    us = sorted({unit[i] for i in idx})
    k = {u: j for j, u in enumerate(us)}
    out = np.zeros((len(us),) + X.shape[1:], np.int64)
    np.add.at(out, np.array([k[unit[i]] for i in idx]), X[idx])
    return out, us


def boot(U, stat, nb=2000, seed=0):
    """Percentile bootstrap over units (seeds held fixed). U [n_units, ...]; stat(summed counts) -> array.
    Returns the 2.5 and 97.5 percentiles, or None for fewer than two units."""
    n = len(U)
    if n < 2:
        return None
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(nb)])
    S = np.tensordot(W, U, axes=(1, 0))
    v = np.array([stat(S[b]) for b in range(nb)])
    return np.percentile(v, [2.5, 97.5], axis=0)


def alt_of_run(run_id):
    return int(re.match(r'uav_(\d+)_Meter', run_id).group(1))
