"""c3i_e8.py — numbers for Supplementary Table S36 (false-alarm rate on ALL crack-free tiles of Özgenel and QRCD)
and checks of the main-text numbers.  Reads results/revision/e8/allcf_<ds>.npz (per tile: fold, photo group, source subset kept/new,
ncomp[tile, arm] = number of predicted components of at least 10 px) and asserts the rates against summary_allcf.json (1e-6).
False alarm: ncomp >= 1.  Intervals: photo-group bootstrap, 2,000 resamples, percentile 95% (recomputed here; compared with the JSON).
Writes out/c3i_e8.json.  CPU only.
"""
import os
RESULTS_ROOT = os.environ.get('TTSR_RESULTS_ROOT', 'TTSR_RESULTS_ROOT-not-set')
PAPER_SRC = os.environ.get('TTSR_PAPER_SRC', 'TTSR_PAPER_SRC-not-set')
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, '..', 'supplementary')
E8 = RESULTS_ROOT + r'\results\revision\e8'
SJ = json.load(open(f'{E8}/summary_allcf.json'))
NB = 2000
ARMS = ['hr', 'bic2', 'usm2', 'sir2', 'rsr2', 'bic3', 'usm3', 'sir3', 'rsr3']

def boot(fa, idx, seed):
    rng = np.random.default_rng(seed); bs = np.empty(NB)
    for k in range(NB):
        pick = np.concatenate([idx[g] for g in rng.integers(0, len(idx), len(idx))])
        bs[k] = fa[pick].mean() * 100
    return [float(x) for x in np.percentile(bs, [2.5, 97.5])]

def main():
    R = {}
    for di, ds in enumerate(('OZ', 'QR')):
        z = np.load(f'{E8}/allcf_{ds}.npz', allow_pickle=True)
        arms = z['arms'].tolist(); assert arms == ARMS == SJ[ds]['arms'], arms
        fa = z['ncomp'] > 0
        src = z['source'].tolist(); grp = z['groups']
        kept = np.array([s == 'kept' for s in src]); new = ~kept
        assert set(src) <= {'kept', 'new'} and kept.sum() == SJ[ds]['n_kept'] and new.sum() == SJ[ds]['n_new'] and len(src) == SJ[ds]['n'], ds
        ug, inv = np.unique(grp, return_inverse=True); assert len(ug) == SJ[ds]['photos']
        order = np.argsort(inv); bd = np.searchsorted(inv[order], np.arange(len(ug) + 1))
        idx = [order[bd[g]:bd[g + 1]] for g in range(len(ug))]
        rows = {}
        for ai, a in enumerate(arms):
            est, k_, n_ = fa[:, ai].mean() * 100, fa[kept, ai].mean() * 100, fa[new, ai].mean() * 100
            assert abs(est - SJ[ds]['est'][ai]) < 1e-6 and abs(k_ - SJ[ds]['kept'][ai]) < 1e-6 and abs(n_ - SJ[ds]['new'][ai]) < 1e-6, (ds, a)
            lo, hi = boot(fa[:, ai], idx, 51000 + 100 * di + ai)
            rows[a] = dict(all=float(est), lo=lo, hi=hi, lo_json=SJ[ds]['lo'][ai], hi_json=SJ[ds]['hi'][ai], kept=float(k_), new=float(n_),
                           n_fa=int(fa[:, ai].sum()), folds=sorted(set(z['folds'].tolist())))
        R[ds] = dict(n=int(len(src)), photos=int(len(ug)), n_kept=int(kept.sum()), n_new=int(new.sum()), rows=rows)
        print(ds, 'ok; max |CI - JSON CI| =', max(max(abs(v['lo'] - v['lo_json']), abs(v['hi'] - v['hi_json'])) for v in rows.values()).__round__(3))
    C = {}
    oz, qr = R['OZ']['rows'], R['QR']['rows']
    C['OZ_kept_vs_all_max_abs_diff'] = max(abs(v['kept'] - v['all']) for v in oz.values())
    C['OZ_new_vs_all_max_abs_diff'] = max(abs(v['new'] - v['all']) for v in oz.values())
    C['ratio_rsr3_over_sir3_OZ'] = oz['rsr3']['all'] / oz['sir3']['all']
    C['ratio_rsr2_over_sir2_OZ'] = oz['rsr2']['all'] / oz['sir2']['all']
    C['QR_kept_vs_new_gt3'] = [(a, round(v['kept'], 1), round(v['new'], 1)) for a, v in qr.items() if abs(v['kept'] - v['new']) > 3]
    C['QR_overlap_rsr3_sir3'] = not (qr['rsr3']['lo'] > qr['sir3']['hi'] or qr['sir3']['lo'] > qr['rsr3']['hi'])
    C['OZ_rsr3_separated_from_sir3_and_bic3'] = bool(oz['rsr3']['lo'] > oz['sir3']['hi'] and oz['rsr3']['lo'] > oz['bic3']['hi'])
    C['OZ_sir3_separated_from_bic3'] = bool(oz['sir3']['lo'] > oz['bic3']['hi'])
    C['OZ_hr_above_all_upsampled'] = bool(oz['hr']['all'] > max(v['all'] for a, v in oz.items() if a != 'hr'))
    R['checks'] = C
    json.dump(R, open(os.path.join(OUT, 'c3i_e8.json'), 'w'), indent=1)
    for ds in ('OZ', 'QR'):
        print(ds, {a: f"{v['all']:.1f} [{v['lo']:.1f}, {v['hi']:.1f}] kept {v['kept']:.1f} new {v['new']:.1f}" for a, v in R[ds]['rows'].items()})
    print(json.dumps(C, indent=1))

if __name__ == '__main__':
    main()
