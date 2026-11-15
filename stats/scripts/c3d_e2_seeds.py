"""c3d_e2_seeds.py — group-bootstrap intervals for the multi-seed comparisons (Table S29a).
Per dataset (OZ, YCD, C5), seed (0, 1, 2) and version (all tiles / crack-free tiles excluded), the three x3 comparisons
  SR - bicubic            = HR-trained + SwinIR-S x3  -  HR-trained + bicubic x3
  information gain        = SR-retrained             -  bicubic-retrained
  retraining gap  = HR-trained + SwinIR-S x3  -  bicubic-retrained
are recomputed from the per-image npz rows (seed 0 from results/unet_pub and
results/unet, seeds 1-2 from results/rev1113/e2) and bootstrapped with the routine of c3_stats.py (c3_stats.boot: 2,000 resamples of
source-photograph groups, percentile 95%/90% intervals, normal-approximation p).  Point estimates are asserted to equal
summary_e2a.json.  Seeds: 5000 + 100*i_ds + 10*seed + k (new family).
Writes out/c3d_e2_seeds.json.
"""
import os
RESULTS_ROOT = os.environ.get('TTSR_RESULTS_ROOT', 'TTSR_RESULTS_ROOT-not-set')
PAPER_SRC = os.environ.get('TTSR_PAPER_SRC', 'TTSR_PAPER_SRC-not-set')
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c3_stats import ROOT, OUT, META, iou, boot

E2 = json.load(open(f'{ROOT}/results/rev1113/e2/summary_e2a.json'))
DS3 = ['OZ', 'YCD', 'ST', 'C5', 'DC', 'QR']
CMP = [('sr_minus_bic', 'hr_sir3', 'hr_bic3'), ('info_gain', 'ret_sir3', 'ret_bic3'), ('cost_not_retrain', 'hr_sir3', 'ret_bic3')]


def paths(ds, f, s):
    if s == 0:
        return f'{ROOT}/results/unet_pub/{ds}_hr_f{f}_s0.npz', f'{ROOT}/results/unet/{ds}_bic3_f{f}_s0.npz', f'{ROOT}/results/unet/{ds}_sir3_f{f}_s0.npz'
    return tuple(f'{ROOT}/results/rev1113/e2/{ds}_{p}_f{f}_s{s}.npz' for p in ('hr', 'bic3', 'sir3'))


def load(ds, s):
    """per-stem (I, U, G) for the four model/input combinations, five folds pooled"""
    H = {k: {} for k in ('hr_bic3', 'hr_sir3', 'ret_bic3', 'ret_sir3')}
    for f in range(5):
        hp, bp, sp = paths(ds, f, s)
        for p, pairs in ((hp, (('hr_bic3', 'bic3'), ('hr_sir3', 'sir3'))), (bp, (('ret_bic3', 'bic3'),)), (sp, (('ret_sir3', 'sir3'),))):
            z = np.load(p, allow_pickle=True); al = z['arms'].tolist(); stems = z['stems'].tolist()
            for key, arm in pairs:
                j = al.index(arm)
                for st, r in zip(stems, z['rows'][:, j]):
                    H[key][st] = (r[0], r[1], r[3])
    return H


R = {}
for i, ds in enumerate(DS3):
    R[ds] = {}
    for s in (0, 1, 2):
        H = load(ds, s)
        st_all = sorted(H['hr_bic3'])
        for k in H:
            assert sorted(H[k]) == st_all, (ds, s, k)
        G = np.array([H['hr_bic3'][x][2] for x in st_all])
        for k in H:
            assert np.allclose([H[k][x][2] for x in st_all], G), (ds, s, k)
        for ver, st in (('main', st_all), ('excl_crackfree', [x for x, g in zip(st_all, G) if g > 0])):
            grp = np.array([META[ds][x]['group'] for x in st])
            A = lambda k: np.array([H[k][x][:2] for x in st], float)
            e = dict(n_images=len(st), n_groups=int(len(set(grp))))
            for k, (q, a, b) in enumerate(CMP):
                e[q] = boot(A(a), A(b), grp, 5000 + 100 * i + 10 * s + k)
                ref = E2[ds][ver]['per_seed'][str(s)][q]
                assert abs(e[q]['d'] - ref) < 1e-6, (ds, s, ver, q, e[q]['d'], ref)
            R[ds].setdefault(ver, {})[str(s)] = e
            print(ds, 'seed', s, ver, len(st), e['n_groups'], ' | '.join('%s %+.2f [%+.2f, %+.2f]' % (q, e[q]['d'], *e[q]['ci95']) for q, _, _ in CMP))
json.dump(R, open(os.path.join(OUT, 'c3d_e2_seeds.json'), 'w'), indent=1)
print('->', os.path.join(OUT, 'c3d_e2_seeds.json'))
