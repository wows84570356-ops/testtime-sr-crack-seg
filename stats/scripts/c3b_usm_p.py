"""c3b_usm_p.py — p-values for SR minus the TUNED unsharp mask (radius/amount chosen on the four
training folds, 'usmcv'), which the evaluation script only reported with a 1,000-resample interval.  Same definitions as the paper:
paired IoU difference, group bootstrap (source photographs), normal-approximation two-sided p from the bootstrap SE,
Holm within the family of 12 (dataset x scale) per SR model.  Reads results/rev_unet (per-image S matrix) and
results/rev_usmtest (unsharp grid on the test folds) through the helper functions of the evaluation script; CPU only.
Writes out/c3b_usm_p.json / .md.  Requires numpy and scipy only.
"""
import os
RESULTS_ROOT = os.environ.get('TTSR_RESULTS_ROOT', 'TTSR_RESULTS_ROOT-not-set')
PAPER_SRC = os.environ.get('TTSR_PAPER_SRC', 'TTSR_PAPER_SRC-not-set')
import json, os, sys
import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out')
SCR = PAPER_SRC + r'\scripts'
sys.path.insert(0, SCR)
import sr_alias
import importlib.util
spec = importlib.util.spec_from_file_location('rev_eval2_legacy_a', os.path.join(SCR, 'rev_eval2_legacy_a.py'))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
DSS = ['OZ', 'YCD', 'ST', 'C5', 'DC', 'QR']
DSN = {'OZ': 'Ozgenel', 'YCD': 'YCD', 'ST': 'SteelCrack', 'C5': 'Crack500', 'DC': 'DeepCrack', 'QR': 'QRCD'}
NB = 2000


def holm(ps):
    ps = np.asarray(ps, float); n = len(ps); o = np.argsort(ps); adj = np.empty(n); run = 0
    for k, i in enumerate(o):
        run = max(run, (n - k) * ps[i]); adj[i] = min(run, 1.0)
    return adj


def boot_diff(S, ia, ib, idx, seed):
    rng = np.random.default_rng(seed)
    allm = np.arange(S.shape[0])
    f = lambda pk: m.iou05(S, ia, pk) - m.iou05(S, ib, pk)
    d = f(allm)
    bs = np.empty(NB)
    for k in range(NB):
        pick = np.concatenate([idx[g] for g in rng.integers(0, len(idx), len(idx))])
        bs[k] = f(pick)
    lo, hi = np.percentile(bs, [2.5, 97.5]); se = bs.std(ddof=1)
    return dict(d=float(d), lo=float(lo), hi=float(hi), se=float(se), p=float(2 * norm.sf(abs(d) / se)) if se > 0 else 0.0)


def main():
    R = {}
    for ds in DSS:
        D = m.load('unet', 'hr', ds)
        D['arms'] = sr_alias.arms(D['arms'])
        U = m.usm_cv('unet', ds)
        assert U is not None, ds
        st = D['stems']; idx = m.groups_idx(D['grp'])
        for s in (2, 3):
            extra = np.zeros((len(st), 2, 12))
            for c, key in enumerate(('cv', 'oracle')):
                extra[:, c, :2] = np.array([U[s][key][x] for x in st])
            S = np.concatenate([D['S'], extra], 1); arms = D['arms'] + ['usmcv', 'usmorc']
            for model, arm in (('sir', f'legacy_a{s}'),):
                if arm not in arms:
                    continue
                ia = arms.index(arm)
                r = {'choices_per_fold': U[s]['choices'], 'oracle_setting': U[s]['oracle_arm'], 'n_groups': len(idx)}
                r['sr_minus_tuned_usm'] = boot_diff(S, ia, arms.index('usmcv'), idx, 7000 + 100 * s + DSS.index(ds))
                r['sr_minus_oracle_usm'] = boot_diff(S, ia, arms.index('usmorc'), idx, 8000 + 100 * s + DSS.index(ds))
                r['tuned_usm_minus_default_usm'] = boot_diff(S, arms.index('usmcv'), arms.index(f'usm{s}'), idx, 9000 + 100 * s + DSS.index(ds))
                R[f'{model}.{ds}.x{s}'] = r
                print(ds, s, {k: (round(v['d'], 2), round(v['p'], 4)) for k, v in r.items() if isinstance(v, dict)}, flush=True)
    for key in ('sr_minus_tuned_usm', 'sr_minus_oracle_usm', 'tuned_usm_minus_default_usm'):
        ks = sorted(R); adj = holm([R[k][key]['p'] for k in ks])
        for k, a in zip(ks, adj):
            R[k][key]['p_holm'] = float(a)
    json.dump(R, open(os.path.join(OUT, 'c3b_usm_p.json'), 'w'), indent=1)
    fmt_p = lambda p: '<1e-10' if p < 1e-10 else f'{p:.2e}' if p < 1e-3 else f'{p:.3f}'
    L = ['# SR (SwinIR-S) minus tuned unsharp mask (HR-trained U-Net, five folds); group bootstrap 2,000; Holm within 12\n',
         '| Dataset | Scale | tuned setting per fold | diff | 95% CI | p | Holm p | vs oracle unsharp: diff [CI] | tuned - default unsharp |',
         '|---|---|---|---|---|---|---|---|---|']
    for ds in DSS:
        for s in (2, 3):
            r = R[f'sir.{ds}.x{s}']; a = r['sr_minus_tuned_usm']; b = r['sr_minus_oracle_usm']; c = r['tuned_usm_minus_default_usm']
            L.append(f"| {DSN[ds]} | x{s} | {'; '.join(r['choices_per_fold'])} | {a['d']:+.2f} | [{a['lo']:+.2f}, {a['hi']:+.2f}] | {fmt_p(a['p'])} | {fmt_p(a['p_holm'])} | {b['d']:+.2f} [{b['lo']:+.2f}, {b['hi']:+.2f}] | {c['d']:+.2f} |")
    open(os.path.join(OUT, 'c3b_usm_p.md'), 'w', encoding='utf-8').write('\n'.join(L))
    print('->', OUT)


if __name__ == '__main__':
    main()
