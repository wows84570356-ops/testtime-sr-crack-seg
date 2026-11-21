"""c3h_e6.py — numbers for Supplementary Table S35 (single-factor degradation sweep and unseen degradations) and
checks of the main-text statements.  Reads results/revision/e6/<ds>_f{0..4}.npz (rows[n_img, 17 conditions, 5 arms, 4] = I, U, P, G)
and asserts the pooled IoU of every condition x arm against results/revision/e6/summary_e6.json (1e-6).
Intervals: group bootstrap (source photographs), 2,000 resamples, percentile 95%, for the four differences
SR - unsharp, SR fine-tuned - unsharp, Aug - SR, Aug - SR fine-tuned.  Writes out/c3h_e6.json.  CPU only.
"""
import os
RESULTS_ROOT = os.environ.get('TTSR_RESULTS_ROOT', 'TTSR_RESULTS_ROOT-not-set')
PAPER_SRC = os.environ.get('TTSR_PAPER_SRC', 'TTSR_PAPER_SRC-not-set')
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, '..', 'supplementary')
ROOT = RESULTS_ROOT + r''
E6 = f'{ROOT}/results/revision/e6'
DSS = ['OZ', 'YCD', 'ST', 'C5', 'DC', 'QR']
NB = 2000
META = {ds: json.load(open(f'{ROOT}/data/{ds}/meta.json')) for ds in DSS}
SJ = json.load(open(f'{E6}/summary_e6.json'))
ARMS = ['bic', 'usm', 'sr', 'srft', 'aug']
DIFF = {'sr_usm': ('sr', 'usm'), 'srft_usm': ('srft', 'usm'), 'aug_sr': ('aug', 'sr'), 'aug_srft': ('aug', 'srft')}
SINGLE = ['clean', 'blur0.3', 'blur0.6', 'blur0.9', 'blur1.2', 'noise2', 'noise5', 'noise10', 'jpeg95', 'jpeg85', 'jpeg70', 'jpeg50']
UNSEEN = ['motion5', 'defocus1.5', 'poisson5', 'gamma0.6', 'gamma1.6']
iou = lambda IU: IU[:, 0].sum() / max(IU[:, 1].sum(), 1) * 100

def boot(a, b, idx, seed):
    rng = np.random.default_rng(seed); bs = np.empty(NB)
    for k in range(NB):
        pick = np.concatenate([idx[g] for g in rng.integers(0, len(idx), len(idx))])
        bs[k] = iou(a[pick]) - iou(b[pick])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(lo), float(hi)

def main():
    R = {'iou': {}, 'diff': {}, 'n': {}, 'groups': {}}
    for di, ds in enumerate(DSS):
        rows, stems = [], []
        conds = arms = None
        for f in range(5):
            z = np.load(f'{E6}/{ds}_f{f}.npz', allow_pickle=True)
            c, a = z['conds'].tolist(), z['arms'].tolist()
            assert conds in (None, c) and arms in (None, a); conds, arms = c, a
            rows.append(z['rows']); stems += z['stems'].tolist()
        assert arms == ARMS and conds == SINGLE + UNSEEN, (arms, conds)
        X = np.concatenate(rows)
        assert len(set(stems)) == len(stems) == len(META[ds]), ds
        grp = np.array([META[ds][s]['group'] for s in stems])
        ug, inv = np.unique(grp, return_inverse=True)
        order = np.argsort(inv); bd = np.searchsorted(inv[order], np.arange(len(ug) + 1))
        idx = [order[bd[g]:bd[g + 1]] for g in range(len(ug))]
        R['n'][ds] = len(stems); R['groups'][ds] = len(ug)
        for ci, cond in enumerate(conds):
            v = {a: float(iou(X[:, ci, ai, :2])) for ai, a in enumerate(arms)}
            for a in arms:
                assert abs(v[a] - SJ[ds][cond][a]) < 1e-6, (ds, cond, a, v[a], SJ[ds][cond][a])
            R['iou'][f'{ds}.{cond}'] = v
            d = {}
            for qi, (k, (a, b)) in enumerate(DIFF.items()):
                A, B = X[:, ci, arms.index(a), :2], X[:, ci, arms.index(b), :2]
                lo, hi = boot(A, B, idx, 41000 + 1000 * qi + 100 * ci + di)
                d[k] = dict(d=v[a] - v[b], lo=lo, hi=hi)
            R['diff'][f'{ds}.{cond}'] = d
        print(ds, 'ok', flush=True)
    C = {}
    FAM = {'blur': ['blur0.3', 'blur0.6', 'blur0.9', 'blur1.2'], 'noise': ['noise2', 'noise5', 'noise10'], 'jpeg': ['jpeg95', 'jpeg85', 'jpeg70', 'jpeg50']}
    first_neg, monotone = {}, {}
    for ds in DSS:
        for fam, cl in FAM.items():
            seq = [R['diff'][f'{ds}.{c}']['sr_usm']['d'] for c in ['clean'] + cl]
            neg = [c for c, dv in zip(cl, seq[1:]) if dv < 0]
            first_neg[f'{ds}.{fam}'] = neg[0] if neg else None
            signs = [dv < 0 for dv in seq[1:]]
            back_pos = any(signs[i] and not signs[j] for i in range(len(signs)) for j in range(i + 1, len(signs)))
            incr = [(cl[i], seq[i + 1], cl[i + 1], seq[i + 2]) for i in range(len(cl) - 1) if seq[i + 2] > seq[i + 1] + 1e-9]
            monotone[f'{ds}.{fam}'] = dict(seq=[round(x, 2) for x in seq], turns_positive_again=back_pos, increases=incr)
    C['first_negative_strength'] = first_neg; C['monotonicity'] = monotone
    aug_both = [(ds, c) for ds in DSS for c in SINGLE if R['diff'][f'{ds}.{c}']['aug_sr']['d'] > 0 and R['diff'][f'{ds}.{c}']['aug_srft']['d'] > 0]
    aug_not = [(ds, c) for ds in DSS for c in SINGLE if (ds, c) not in aug_both]
    C['single_aug_above_both'] = dict(n=len(aug_both), of=len(DSS) * len(SINGLE), exceptions=aug_not,
                                      above_sr=sum(R['diff'][f'{ds}.{c}']['aug_sr']['d'] > 0 for ds in DSS for c in SINGLE),
                                      above_srft=sum(R['diff'][f'{ds}.{c}']['aug_srft']['d'] > 0 for ds in DSS for c in SINGLE))
    un_both = [(ds, c) for ds in DSS for c in UNSEEN if R['diff'][f'{ds}.{c}']['aug_sr']['d'] > 0 and R['diff'][f'{ds}.{c}']['aug_srft']['d'] > 0]
    C['unseen_aug_above_both'] = dict(n=len(un_both), of=len(DSS) * len(UNSEEN), exceptions=[(ds, c) for ds in DSS for c in UNSEEN if (ds, c) not in un_both])
    C['srft_above_sr'] = {c: [ds for ds in DSS if R['iou'][f'{ds}.{c}']['srft'] > R['iou'][f'{ds}.{c}']['sr']] for c in UNSEEN}
    C['spot'] = {'OZ.blur0.9': R['iou']['OZ.blur0.9'], 'ST.poisson5': R['iou']['ST.poisson5']}
    R['checks'] = C
    json.dump(R, open(os.path.join(OUT, 'c3h_e6.json'), 'w'), indent=1)
    print('\n(i) first strength at which SR(original) - unsharp < 0:')
    for fam in FAM:
        print('  ', fam, {ds: first_neg[f'{ds}.{fam}'] for ds in DSS})
    print('(vi) monotonicity (sequence clean->strong; turns positive again?; increases):')
    for k, v in monotone.items():
        if v['turns_positive_again'] or v['increases']:
            print('  ', k, v)
    print('(ii) single-factor: Aug above both SR:', C['single_aug_above_both']['n'], '/', C['single_aug_above_both']['of'],
          ' above SR:', C['single_aug_above_both']['above_sr'], ' above SRft:', C['single_aug_above_both']['above_srft'])
    print('     exceptions:', aug_not)
    print('(iii) unseen: Aug above both:', C['unseen_aug_above_both']['n'], '/', C['unseen_aug_above_both']['of'], ' exceptions:', C['unseen_aug_above_both']['exceptions'])
    print('(iv) SR fine-tuned above original, per unseen condition:', {c: (len(v), v) for c, v in C['srft_above_sr'].items()})
    print('(v) spot:', {k: {a: round(x, 1) for a, x in v.items()} for k, v in C['spot'].items()})

if __name__ == '__main__':
    main()
