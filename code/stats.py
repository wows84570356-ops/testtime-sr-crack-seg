"""Paired comparisons from the released per-image CSV files: group bootstrap, normal-approximation p, Holm, TOST.

Reproduces the statistics of the paper from results/per_image/*.csv and folds/*_folds.csv:
  python stats.py --csv ../results/per_image/hr_trained_unet.csv --folds ../folds --dataset Ozgenel \
      --a swinir_s_x3 --b bicubic_x3
prints the paired IoU difference a-b, the 95% and 90% percentile intervals of a group-level bootstrap
(2,000 resamples of source groups), the two-sided p from a normal approximation with the bootstrap SE,
and the TOST equivalence verdict for margins 1, 1.5, 2, 3 IoU points.  --holm takes several a/b pairs
(a1:b1,a2:b2,...) and applies the Holm correction within that family.
Uncertainty is sampling uncertainty over source groups conditional on the trained models; training
(fold / seed) variability is not included.
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import numpy as np
from scipy.stats import norm

NB = 2000


def load(csv_path, folds_dir, dataset, seed=0, training='hr_trained'):
    """-> {input: {image: (I, U)}}, {image: group}"""
    per, groups = defaultdict(dict), {}
    with open(csv_path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['dataset'] != dataset or int(r['seed']) != seed or r['segmenter_training'] != training:
                continue
            per[r['input']][r['image']] = (float(r['intersection_px']), float(r['union_px']))
    with open(os.path.join(folds_dir, f'{dataset}_folds.csv'), newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            groups[r['image']] = r['source_group']
    return per, groups


def iou(x):
    return 100 * x[:, 0].sum() / max(x[:, 1].sum(), 1)


def paired_boot(per, groups, a, b, seed=0, nb=NB):
    stems = sorted(set(per[a]) & set(per[b]))
    if not stems:
        raise SystemExit(f'no common images for inputs {a!r} and {b!r}')
    A = np.array([per[a][s] for s in stems]); B = np.array([per[b][s] for s in stems])
    grp = np.array([groups[s] for s in stems])
    ug, inv = np.unique(grp, return_inverse=True)
    order = np.argsort(inv); bd = np.searchsorted(inv[order], np.arange(len(ug) + 1))
    idx = [order[bd[g]:bd[g + 1]] for g in range(len(ug))]
    rng = np.random.default_rng(seed)
    d = iou(A) - iou(B)
    bs = np.empty(nb)
    for k in range(nb):
        pick = np.concatenate([idx[g] for g in rng.integers(0, len(ug), len(ug))])
        bs[k] = iou(A[pick]) - iou(B[pick])
    lo95, hi95, lo90, hi90 = np.percentile(bs, [2.5, 97.5, 5, 95])
    se = bs.std(ddof=1)
    return dict(diff=float(d), ci95=(float(lo95), float(hi95)), ci90=(float(lo90), float(hi90)), se=float(se),
                p=float(2 * norm.sf(abs(d) / se)) if se > 0 else 0.0, n_images=len(stems), n_groups=len(ug))


def holm(ps):
    ps = np.asarray(ps, float); m = len(ps); o = np.argsort(ps); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * ps[i]); adj[i] = min(run, 1.0)
    return adj


def tost(ci90, margin):
    return ci90[0] > -margin and ci90[1] < margin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True); ap.add_argument('--folds', required=True); ap.add_argument('--dataset', required=True)
    ap.add_argument('--training', default='hr_trained', help="segmenter_training value, e.g. hr_trained, retrained_bicubic_x3, augmentation_trained")
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--a'); ap.add_argument('--b')
    ap.add_argument('--holm', help='family of comparisons a1:b1,a2:b2,...')
    args = ap.parse_args()
    per, groups = load(args.csv, args.folds, args.dataset, args.seed, args.training)
    pairs = [tuple(x.split(':')) for x in args.holm.split(',')] if args.holm else [(args.a, args.b)]
    res = [paired_boot(per, groups, a, b, seed=i) for i, (a, b) in enumerate(pairs)]
    adj = holm([r['p'] for r in res])
    for (a, b), r, ph in zip(pairs, res, adj):
        eq = ' '.join(f'eq{m:g}={"yes" if tost(r["ci90"], m) else "no"}' for m in (1, 1.5, 2, 3))
        print(f"{args.dataset} {a} - {b}: diff {r['diff']:+.2f} 95%CI [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] "
              f"90%CI [{r['ci90'][0]:+.2f}, {r['ci90'][1]:+.2f}] p={r['p']:.3g} Holm={ph:.3g} groups={r['n_groups']} images={r['n_images']} {eq}")


if __name__ == '__main__':
    main()
