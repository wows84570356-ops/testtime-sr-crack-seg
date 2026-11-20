"""c3c_x4.py — x4 supplement with group-bootstrap intervals.
Reads results/revision/e3/<ds>_hr_f<k>_s0.npz (arms hr, bic4, usm4, sir4; five folds, seed 0) and, for the x3
comparison columns, results/unet_pub/<ds>_hr_f<k>_s0.npz (arms bic3, usm3, sir3).  Same group bootstrap as c3_stats.py
(2,000 resamples of source groups, percentile intervals, normal-approximation p with the bootstrap SE).
Seeds: 4000 + 10*i + n (new family; the x3 SR-bicubic values reproduce c3_stats F1 up to the seed, which differs here).
Writes out/c3c_x4.json.
"""
import os
RESULTS_ROOT = os.environ.get('TTSR_RESULTS_ROOT', 'TTSR_RESULTS_ROOT-not-set')
PAPER_SRC = os.environ.get('TTSR_PAPER_SRC', 'TTSR_PAPER_SRC-not-set')
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c3_stats import ROOT, OUT, DSS, DSN, META, iou, boot, holm

def load(sub, ds, arms):
    H = {a: {} for a in arms}
    for f in range(5):
        z = np.load(f'{ROOT}/results/{sub}/{ds}_hr_f{f}_s0.npz', allow_pickle=True)
        al = z['arms'].tolist()
        for a in arms:
            j = al.index(a)
            for st, r in zip(z['stems'].tolist(), z['rows'][:, j]):
                H[a][st] = (r[0], r[1])
    return H

R = {}
for i, ds in enumerate(DSS):
    H4 = load('revision/e3', ds, ['hr', 'bic4', 'usm4', 'sir4'])
    H3 = load('unet_pub', ds, ['bic3', 'usm3', 'sir3'])
    st = sorted(H4['bic4']); assert st == sorted(H3['bic3']) == sorted(H4['hr']), ds
    g = np.array([META[ds][x]['group'] for x in st])
    A = lambda H, a: np.array([H[a][x] for x in st], float)
    e = dict(n_images=len(st), n_groups=int(len(set(g))),
             iou={a: float(iou(A(H4, a))) for a in ['hr', 'bic4', 'usm4', 'sir4']})
    e['iou'].update({a: float(iou(A(H3, a))) for a in ['bic3', 'usm3', 'sir3']})
    e['sir4_bic4'] = boot(A(H4, 'sir4'), A(H4, 'bic4'), g, 4000 + 10 * i + 0)
    e['sir4_usm4'] = boot(A(H4, 'sir4'), A(H4, 'usm4'), g, 4000 + 10 * i + 1)
    e['sir3_bic3'] = boot(A(H3, 'sir3'), A(H3, 'bic3'), g, 4000 + 10 * i + 2)
    e['sir3_usm3'] = boot(A(H3, 'sir3'), A(H3, 'usm3'), g, 4000 + 10 * i + 3)
    R[ds] = e
    print(ds, len(st), e['n_groups'], {k: round(v, 1) for k, v in e['iou'].items()},
          'x4 SR-bic %+.2f [%+.2f, %+.2f]' % (e['sir4_bic4']['d'], *e['sir4_bic4']['ci95']),
          'x4 SR-usm %+.2f [%+.2f, %+.2f]' % (e['sir4_usm4']['d'], *e['sir4_usm4']['ci95']))
for key in ('sir4_bic4', 'sir4_usm4'):
    ph = holm([R[ds][key]['p'] for ds in DSS])
    for ds, p in zip(DSS, ph):
        R[ds][key]['p_holm6'] = float(p)
json.dump(R, open(os.path.join(OUT, 'c3c_x4.json'), 'w'), indent=1)
print('->', os.path.join(OUT, 'c3c_x4.json'))
