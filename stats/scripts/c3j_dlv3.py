"""c3j_dlv3.py — numbers for Supplementary Table S38 (DeepLabV3+ with MobileNetV2 encoder) and a
cell-by-cell check of the DeepLabV3+ block of tab_seg2.tex against results/revision/e1_dlv3mb2/summary.json.
Per-fold values are recomputed from the per-image npz files; the pooled values are asserted against summary.json (1e-6).
Intervals (95%, 90%) are taken from summary.json (group bootstrap, 2,000 resamples, seed 0).
Also checks the ranges quoted in the main text and the HR IoU difference to the U-Net (tab_gain.tex HR column).
Writes out/c3j_dlv3.json.  CPU only; nothing is retyped.
"""
import os
RESULTS_ROOT = os.environ.get('TTSR_RESULTS_ROOT', 'TTSR_RESULTS_ROOT-not-set')
PAPER_SRC = os.environ.get('TTSR_PAPER_SRC', 'TTSR_PAPER_SRC-not-set')
import json, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, '..', 'supplementary')
PS = PAPER_SRC + r''
E1 = RESULTS_ROOT + r'\results\revision\e1_dlv3mb2'
SEL = RESULTS_ROOT + r'\results\revision\e1_select\dlv3mb2_select.json'
DSS = ['OZ', 'YCD', 'ST', 'C5', 'DC', 'QR']
ARMS = ['hr', 'bic2', 'usm2', 'sir2', 'bic3', 'usm3', 'sir3', 'ret_bic3', 'ret_sir3']
CMP = {'sr_bic2': ('sir2', 'bic2'), 'sr_bic3': ('sir3', 'bic3'), 'sr_usm3': ('sir3', 'usm3'), 'info_gain': ('ret_sir3', 'ret_bic3'), 'cost': ('sir3', 'ret_bic3')}
SJ = json.load(open(os.path.join(E1, 'summary.json')))
iou = lambda IU: IU[:, 0].sum() / IU[:, 1].sum() * 100
DSX = {'{\\"O}zgenel': 'OZ', 'YCD': 'YCD', 'SteelCrack': 'ST', 'Crack500': 'C5', 'DeepCrack': 'DC', 'QRCD': 'QR'}

def fold_arrays(ds, f):
    zh = np.load(f'{E1}/{ds}_hr_f{f}_s0.npz', allow_pickle=True)
    zb = np.load(f'{E1}/{ds}_bic3_f{f}_s0.npz', allow_pickle=True)
    zs = np.load(f'{E1}/{ds}_sir3_f{f}_s0.npz', allow_pickle=True)
    Ah, Ab, As = zh['arms'].tolist(), zb['arms'].tolist(), zs['arms'].tolist()
    assert zh['stems'].tolist() == zb['stems'].tolist() == zs['stems'].tolist(), (ds, f)
    X = {a: zh['rows'][:, Ah.index(a), :2] for a in ARMS[:7]}
    X['ret_bic3'] = zb['rows'][:, Ab.index('bic3'), :2]; X['ret_sir3'] = zs['rows'][:, As.index('sir3'), :2]
    return X, zh['stems'].tolist()

def unet_hr_from_tab_gain():
    """HR column of the HR-trained block of tab_gain.tex (one decimal, as printed in the paper)."""
    t = open(os.path.join(PS, 'tab_gain.tex'), encoding='utf-8').read()
    out = {}
    for l in t.splitlines():
        c = [x.strip() for x in l.rstrip(' \\').split('&')]
        hit = [i for i, x in enumerate(c) if x in DSX]
        if hit:
            i = hit[0]; nums = [x for x in c[i + 1:i + 4]]
            if len(nums) == 3 and all(re.fullmatch(r'\d+\.\d', x) for x in nums) and DSX[c[i]] not in out:
                out[DSX[c[i]]] = float(nums[2])
    assert len(out) == 6, out
    assert out == {'OZ': 80.7, 'YCD': 74.1, 'ST': 77.2, 'C5': 63.9, 'DC': 75.6, 'QR': 49.4}, out
    return out

def main():
    R = {'summary': SJ, 'folds': {}, 'equiv_pm2': {}, 'tab_seg2_check': [], 'select': json.load(open(SEL)), 'checks': {}}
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
    num = lambda t: float(t.replace('$-$', '-').strip())
    txt = open(os.path.join(PS, 'tab_seg2.tex'), encoding='utf-8').read()
    blk = txt.split('DeepLabV3+ (MobileNetV2)', 1)[1]
    lines = [l for l in blk.splitlines() if l.rstrip().endswith('\\\\') and l.count('&') == 7]
    assert len(lines) == 6, lines
    fmt1 = lambda v: f'{v:+.1f}' if round(v, 1) != 0 else '0.0'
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
            got.append(f"{fmt1(a)} [{fmt1(lo)}, {fmt1(hi)}]")
        for col, (e, g) in enumerate(zip(exp, got)):
            ok = (e == g)
            R['tab_seg2_check'].append(dict(ds=ds, col=col + 1, expected=e, in_tex=g, ok=ok))
            if not ok:
                print('MISMATCH tab_seg2 DeepLabV3+', ds, 'col', col + 1, 'tex:', g, 'summary.json:', e)
    nbad = sum(not x['ok'] for x in R['tab_seg2_check'])
    print(f'tab_seg2.tex DeepLabV3+ block: {len(R["tab_seg2_check"])} cells checked, {nbad} mismatches')
    E = {ds: SJ[ds]['est'] for ds in DSS}; I = {ds: SJ[ds]['iou'] for ds in DSS}
    UH = unet_hr_from_tab_gain()
    C = R['checks']
    C['hr_below_unet'] = {ds: round(UH[ds] - I[ds]['hr'], 2) for ds in DSS}
    C['sr_bic2_range'] = [min(E[d]['sr_bic2'] for d in DSS), max(E[d]['sr_bic2'] for d in DSS)]
    C['sr_bic3_range'] = [min(E[d]['sr_bic3'] for d in DSS), max(E[d]['sr_bic3'] for d in DSS)]
    C['sr_usm3_five'] = [min(E[d]['sr_usm3'] for d in DSS if d != 'QR'), max(E[d]['sr_usm3'] for d in DSS if d != 'QR')]
    C['sr_usm3_QR'] = [E['QR']['sr_usm3'], SJ['QR']['ci95']['sr_usm3']]
    C['sr_usm3_ci95_excludes0'] = {d: SJ[d]['ci95']['sr_usm3'][0] > 0 for d in DSS}
    C['sr_bic_ci95_excludes0'] = {d: (SJ[d]['ci95']['sr_bic2'][0] > 0, SJ[d]['ci95']['sr_bic3'][0] > 0) for d in DSS}
    C['info_gain_range'] = [min(E[d]['info_gain'] for d in DSS), max(E[d]['info_gain'] for d in DSS)]
    C['info_gain_DC_ci95'] = SJ['DC']['ci95']['info_gain']; C['info_gain_DC_ci90'] = SJ['DC']['ci90']['info_gain']
    C['cost_five_range'] = [min(E[d]['cost'] for d in DSS if d != 'QR'), max(E[d]['cost'] for d in DSS if d != 'QR')]
    C['cost_QR'] = [E['QR']['cost'], SJ['QR']['ci95']['cost']]
    C['guide_x3_excl_C5'] = [min(E[d]['sr_bic3'] for d in DSS if d != 'C5'), max(E[d]['sr_bic3'] for d in DSS if d != 'C5')]
    C['guide_C5_x3'] = E['C5']['sr_bic3']
    C['st_hr'] = [I['ST']['hr'], UH['ST']]
    for k, v in C.items():
        print(f'  {k}: {v}')
    json.dump(R, open(os.path.join(OUT, 'c3j_dlv3.json'), 'w'), indent=1)
    for ds in DSS:
        print(ds, 'equiv±2 (90% CI):', R['equiv_pm2'][ds], ' per-fold SR-bic x3:', [f"{r['cmp']['sr_bic3']:+.2f}" for r in R['folds'][ds]],
              ' IG:', [f"{r['cmp']['info_gain']:+.2f}" for r in R['folds'][ds]], ' cost:', [f"{r['cmp']['cost']:+.2f}" for r in R['folds'][ds]])

if __name__ == '__main__':
    main()
