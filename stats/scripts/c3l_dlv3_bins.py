"""c3l_dlv3_bins.py — SR (SwinIR-S) minus bicubic per crack-width bin for the HR-trained DeepLabV3+ (MobileNetV2), with the same
binning as Figure 2 / Table S14 (median GT crack width of each test image in HR px / scale = LR px; bins <1, 1-1.5, 1.5-2, 2-3, 3-5, >5;
scales separate; bins with fewer than 30 images get no gain), next to the U-Net values recomputed with the same code.
Checks: the image -> bin assignment is identical for the two segmenters (same gmed per stem); the U-Net point estimates and counts equal
paper_data_unet.json dose.bins (source of Table S14 / Figure 2) to 1e-6.  Intervals: group bootstrap, 2,000 resamples, fixed seeds.
Writes out/c3l_dlv3_bins.json.  CPU only.
"""
import os
RESULTS_ROOT = os.environ.get('TTSR_RESULTS_ROOT', 'TTSR_RESULTS_ROOT-not-set')
PAPER_SRC = os.environ.get('TTSR_PAPER_SRC', 'TTSR_PAPER_SRC-not-set')
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, '..', 'supplementary')
PS = PAPER_SRC + r''
ROOT = RESULTS_ROOT + r''
SRC = {'unet': f'{ROOT}/results/unet_pub', 'dlv3': f'{ROOT}/results/revision/e1_dlv3mb2'}
DSS = ['OZ', 'YCD', 'ST', 'C5', 'DC', 'QR']
BINS = [0, 1, 1.5, 2, 3, 5, 1e9]; BLAB = ['<1', '1-1.5', '1.5-2', '2-3', '3-5', '>5']
NB = 2000; MINN = 30
META = {ds: json.load(open(f'{ROOT}/data/{ds}/meta.json')) for ds in DSS}
DB = json.load(open(os.path.join(PS, 'paper_data_unet.json'), encoding='utf-8'))['dose']['bins']
iou = lambda r: r[:, 0].sum() / max(r[:, 1].sum(), 1) * 100

def pooled(model, ds):
    rows, stems = [], []
    for f in range(5):
        z = np.load(f'{SRC[model]}/{ds}_hr_f{f}_s0.npz', allow_pickle=True)
        a = z['arms'].tolist()
        rows.append(z['rows'][:, [a.index(x) for x in ('bic2', 'sir2', 'bic3', 'sir3')]]); stems += z['stems'].tolist()
    return ['bic2', 'sir2', 'bic3', 'sir3'], np.concatenate(rows), stems

def boot(ra, rb, grp, seed):
    d = iou(ra) - iou(rb)
    ug, inv = np.unique(grp, return_inverse=True)
    order = np.argsort(inv); bd = np.searchsorted(inv[order], np.arange(len(ug) + 1))
    idx = [order[bd[g]:bd[g + 1]] for g in range(len(ug))]
    rng = np.random.default_rng(seed); bs = np.empty(NB)
    for k in range(NB):
        pick = np.concatenate([idx[g] for g in rng.integers(0, len(ug), len(ug))])
        bs[k] = iou(ra[pick]) - iou(rb[pick])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return [float(d), float(lo), float(hi)]

def main():
    R = {'bins': {}, 'verdict': {}, 'n_groups_total': {}}
    for di, ds in enumerate(DSS):
        data = {}
        for model in ('unet', 'dlv3'):
            arms, rows, stems = pooled(model, ds)
            data[model] = (rows, stems)
        ru, su = data['unet']; rs, ss = data['dlv3']
        assert sorted(su) == sorted(ss), ds
        order = [ss.index(x) for x in su]; rs = rs[order]
        gmed_u, gmed_s = ru[:, 0, 8], rs[:, 0, 8]
        assert np.allclose(gmed_u, gmed_s, equal_nan=True), (ds, 'gmed differs')
        grp = np.array([META[ds][x]['group'] for x in su])
        for s in (2, 3):
            W = gmed_u / s
            for k, lab in enumerate(BLAB):
                m = (W >= BINS[k]) & (W < BINS[k + 1]); n = int(m.sum())
                ref = DB[f'unet.{ds}.x{s}.{lab}']
                assert ref['n'] == n, (ds, s, lab, n, ref['n'])
                cell = {'n': n}
                for mi, (model, rows) in enumerate((('unet', ru), ('dlv3', rs))):
                    A, B = rows[:, 1 if s == 2 else 3], rows[:, 0 if s == 2 else 2]
                    cell[model] = boot(A[m], B[m], grp[m], 31000 + 1000 * mi + 100 * s + 10 * di + k) if n >= MINN else None
                if n >= MINN:
                    assert abs(cell['unet'][0] - ref['d'][0]) < 1e-6, (ds, s, lab, cell['unet'][0], ref['d'])
                else:
                    assert ref['d'] is None
                R['bins'][f'{ds}.x{s}.{lab}'] = cell
            thin = [(lab, R['bins'][f'{ds}.x{s}.{lab}']['dlv3']) for lab in BLAB[:3] if R['bins'][f'{ds}.x{s}.{lab}']['dlv3']]
            wide = [(lab, R['bins'][f'{ds}.x{s}.{lab}']['dlv3']) for lab in BLAB[4:] if R['bins'][f'{ds}.x{s}.{lab}']['dlv3']]
            if not thin or not wide:
                v = 'not assessable (no reported bin on one side)'
            else:
                cond1 = min(d[0] for _, d in thin) > max(d[0] for _, d in wide)
                cond2 = all((d[1] <= 0 <= d[2]) or d[0] < 1 for _, d in wide)
                v = 'same dependence' if (cond1 and cond2) else ('thin > wide but wide bins not near zero' if cond1 else 'thin bins not above wide bins')
            R['verdict'][f'{ds}.x{s}'] = dict(verdict=v, thin=thin, wide=wide)
        print(ds, 'ok', flush=True)
    G = json.load(open(os.path.join(OUT, 'c3g_segformer_bins.json')))['bins']
    R['lenient'] = {}
    for name, src, key in (('unet', R['bins'], 'unet'), ('segformer', G, 'segformer'), ('dlv3', R['bins'], 'dlv3')):
        hit = tot = 0
        for ds in DSS:
            for s in (2, 3):
                thin = [src[f'{ds}.x{s}.{b}'][key] for b in BLAB[:3] if src[f'{ds}.x{s}.{b}'][key]]
                mid = src[f'{ds}.x{s}.2-3'][key]
                if thin and mid:
                    tot += 1; hit += max(d[0] for d in thin) > mid[0]
        R['lenient'][name] = [hit, tot]
    print('lenient', R['lenient'])
    assert R['lenient']['unet'] == [9, 11] and R['lenient']['segformer'] == [9, 11]
    R['strict'] = {}
    for name, src, key in (('unet', R['bins'], 'unet'), ('segformer', G, 'segformer'), ('dlv3', R['bins'], 'dlv3')):
        hit = tot = 0
        for ds in DSS:
            for s in (2, 3):
                thin = [src[f'{ds}.x{s}.{b}'][key] for b in BLAB[:3] if src[f'{ds}.x{s}.{b}'][key]]
                wide = [src[f'{ds}.x{s}.{b}'][key] for b in BLAB[4:] if src[f'{ds}.x{s}.{b}'][key]]
                if thin and wide:
                    tot += 1
                    hit += min(d[0] for d in thin) > max(d[0] for d in wide) and all((d[1] <= 0 <= d[2]) or d[0] < 1 for d in wide)
        R['strict'][name] = [hit, tot]
    print('strict', R['strict'])
    json.dump(R, open(os.path.join(OUT, 'c3l_dlv3_bins.json'), 'w'), indent=1)
    print('\nper bin: n | U-Net d [lo,hi] | DeepLabV3+ d [lo,hi]')
    for ds in DSS:
        for s in (2, 3):
            print(f'{ds} x{s}:')
            for lab in BLAB:
                c = R['bins'][f'{ds}.x{s}.{lab}']
                f = lambda d: '   --   ' if d is None else f'{d[0]:+6.2f} [{d[1]:+.2f},{d[2]:+.2f}]'
                print(f"   {lab:6s} n={c['n']:5d}  U-Net {f(c['unet'])}   DeepLabV3+ {f(c['dlv3'])}")
            print('   verdict:', R['verdict'][f'{ds}.x{s}']['verdict'])

if __name__ == '__main__':
    main()
