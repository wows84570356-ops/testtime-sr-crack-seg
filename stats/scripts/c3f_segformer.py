"""c3f_segformer.py — numbers for Supplementary Table S33 (SegFormer) and a cell-by-cell check of
the main-text table tab_seg2.tex against results/revision/e1_segformer/summary.json.
Per-fold values are recomputed from the per-image npz files; the pooled values are asserted against summary.json (1e-6).
Intervals (95%, 90%) are taken from summary.json (group bootstrap, 2,000 resamples, seed 0).
Writes out/c3f_segformer.json.  CPU only; nothing is retyped.
"""
import os
RESULTS_ROOT = os.environ.get('TTSR_RESULTS_ROOT', 'TTSR_RESULTS_ROOT-not-set')
PAPER_SRC = os.environ.get('TTSR_PAPER_SRC', 'TTSR_PAPER_SRC-not-set')
import json, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, '..', 'supplementary')
PS = PAPER_SRC + r''
E1 = RESULTS_ROOT + r'\results\revision\e1_segformer'
SEL = RESULTS_ROOT + r'\results\revision\e1_select\segformer_select.json'
DSS = ['OZ', 'YCD', 'ST', 'C5', 'DC', 'QR']
ARMS = ['hr', 'bic2', 'usm2', 'sir2', 'bic3', 'usm3', 'sir3', 'ret_bic3', 'ret_sir3']
CMP = {'sr_bic2': ('sir2', 'bic2'), 'sr_bic3': ('sir3', 'bic3'), 'sr_usm3': ('sir3', 'usm3'), 'info_gain': ('ret_sir3', 'ret_bic3'), 'cost': ('sir3', 'ret_bic3')}
SJ = json.load(open(os.path.join(E1, 'summary.json')))
iou = lambda IU: IU[:, 0].sum() / IU[:, 1].sum() * 100

def fold_arrays(ds, f):
    zh = np.load(f'{E1}/{ds}_hr_f{f}_s0.npz', allow_pickle=True)
    zb = np.load(f'{E1}/{ds}_bic3_f{f}_s0.npz', allow_pickle=True)
    zs = np.load(f'{E1}/{ds}_sir3_f{f}_s0.npz', allow_pickle=True)
    Ah, Ab, As = zh['arms'].tolist(), zb['arms'].tolist(), zs['arms'].tolist()
    assert zh['stems'].tolist() == zb['stems'].tolist() == zs['stems'].tolist(), (ds, f)
    X = {a: zh['rows'][:, Ah.index(a), :2] for a in ARMS[:7]}
    X['ret_bic3'] = zb['rows'][:, Ab.index('bic3'), :2]; X['ret_sir3'] = zs['rows'][:, As.index('sir3'), :2]
    return X, zh['stems'].tolist()

def main():
    R = {'summary': SJ, 'folds': {}, 'equiv_pm2': {}, 'tab_seg2_check': [], 'select': json.load(open(SEL))}
    for ds in DSS:
        pooled = {a: [] for a in ARMS}; rows = []
        for f in range(5):
            X, st = fold_arrays(ds, f)
            for a in ARMS:
                pooled[a].append(X[a])
            v = {a: float(iou(X[a])) for a in ARMS}
            rows.append(dict(fold=f, n=len(st), iou=v, cmp={k: v[a] - v[b] for k, (a, b) in CMP.items()}))
        P = {a: np.concatenate(pooled[a]) for a in ARMS}
        n = len(P['hr']); assert n == SJ[ds]['n'], (ds, n)
        for a in ARMS:
            assert abs(iou(P[a]) - SJ[ds]['iou'][a]) < 1e-6, (ds, a, iou(P[a]), SJ[ds]['iou'][a])
        for k, (a, b) in CMP.items():
            assert abs(iou(P[a]) - iou(P[b]) - SJ[ds]['est'][k]) < 1e-6, (ds, k)
        R['folds'][ds] = rows
        R['equiv_pm2'][ds] = {k: bool(SJ[ds]['ci90'][k][0] > -2 and SJ[ds]['ci90'][k][1] < 2) for k in CMP}
        assert R['equiv_pm2'][ds]['info_gain'] == SJ[ds]['info_gain_equiv_pm2']
    DSX = {'{\\"O}zgenel': 'OZ', 'YCD': 'YCD', 'SteelCrack': 'ST', 'Crack500': 'C5', 'DeepCrack': 'DC', 'QRCD': 'QR'}
    num = lambda t: float(t.replace('$-$', '-').replace('\\textminus{}', '-').replace('\\textminus', '-').strip())
    lines = [l for l in open(os.path.join(PS, 'tab_seg2.tex'), encoding='utf-8').read().splitlines() if l.rstrip().endswith('\\\\') and l.count('&') == 7 and not l.startswith(' &') and 'Dataset' not in l]
    assert len(lines) == 6, lines
    fmt1 = lambda v: f'{v:+.1f}'
    for l in lines:
        c = [x.strip() for x in l.rstrip(' \\').split('&')]
        ds = DSX[c[0]]; S = SJ[ds]
        exp = [f"{S['iou']['hr']:.1f}", f"{S['iou']['bic3']:.1f}", f"{S['iou']['sir3']:.1f}"]
        got = c[1:4]
        for k in ('sr_bic2', 'sr_bic3', 'info_gain', 'cost'):
            exp.append(f"{fmt1(S['est'][k])} [{fmt1(S['ci95'][k][0])}, {fmt1(S['ci95'][k][1])}]")
        for g in c[4:8]:
            m = re.match(r'(\S+)\s*\[(.+?),\s*(.+?)\]', g.replace('$-$', '-'))
            a, lo, hi = (float(m.group(i)) for i in (1, 2, 3))
            got.append(f"{a:+.1f} [{lo:+.1f}, {hi:+.1f}]")
        for col, (e, g) in enumerate(zip(exp, got)):
            ok = (e == g)
            R['tab_seg2_check'].append(dict(ds=ds, col=col + 1, expected=e, in_tex=g, ok=ok))
            if not ok:
                print('MISMATCH tab_seg2', ds, 'col', col + 1, 'tex:', g, 'summary.json:', e)
    nbad = sum(not x['ok'] for x in R['tab_seg2_check'])
    print(f'tab_seg2.tex: {len(R["tab_seg2_check"])} cells checked, {nbad} mismatches')
    json.dump(R, open(os.path.join(OUT, 'c3f_segformer.json'), 'w'), indent=1)
    for ds in DSS:
        print(ds, 'equiv±2 (90% CI):', R['equiv_pm2'][ds], ' per-fold SR-bic x3:', [f"{r['cmp']['sr_bic3']:+.2f}" for r in R['folds'][ds]],
              ' IG:', [f"{r['cmp']['info_gain']:+.2f}" for r in R['folds'][ds]], ' cost:', [f"{r['cmp']['cost']:+.2f}" for r in R['folds'][ds]])

if __name__ == '__main__':
    main()
