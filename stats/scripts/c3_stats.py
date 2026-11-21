"""c3_stats.py — statistics for the supplementary tables (Holm correction and equivalence tests).
Reads only existing per-image results; CPU only.  Writes out/c3_stats.json and c3_tables.md.

Families (per SR model, 12 dataset x scale combinations each; HR-trained U-Net, five folds, seed 0):
  F1  SR - bicubic                     (paper_data_unet.json -> pub.main.<m>.<ds>.x<s>.d_bic ; p, p_holm from report_pub.py)
  F2  SR - best non-learned upsampler   (pub.main.<m>.<ds>.x<s>.d_cls)
  F3  information gain  = SR-retrained - bicubic-retrained   (rev_pub.json retrain.<m>.<ds>.x<s>.A ; bootstrap re-run here
      with the same seeds to obtain the normal-approximation p, then Holm within the 12)
  F4  retraining gap = HR-trained+SR - bicubic-retrained (B, same treatment)
p = two-sided normal approximation with the group-bootstrap SE (2,000 resamples of source groups).
Equivalence (TOST, alpha 0.05): 90% bootstrap interval inside +-margin; margins 1, 1.5, 2, 3 IoU points.
"""
import os
RESULTS_ROOT = os.environ.get('TTSR_RESULTS_ROOT', 'TTSR_RESULTS_ROOT-not-set')
PAPER_SRC = os.environ.get('TTSR_PAPER_SRC', 'TTSR_PAPER_SRC-not-set')
import json, os, sys
import numpy as np
from scipy.stats import norm

PS = PAPER_SRC + r''
ROOT = RESULTS_ROOT + r''
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'supplementary')
os.makedirs(OUT, exist_ok=True)
DSS = ['OZ', 'YCD', 'ST', 'C5', 'DC', 'QR']
DSN = {'OZ': 'Ozgenel', 'YCD': 'YCD', 'ST': 'SteelCrack', 'C5': 'Crack500', 'DC': 'DeepCrack', 'QR': 'QRCD'}
MN = {'sir': 'SwinIR-S', 'ldm': 'DMNet'}
SRS = ['sr_x', 'sir', 'ldm']
NB = 2000
MARGINS = [1.0, 1.5, 2.0, 3.0]
META = {ds: json.load(open(f'{ROOT}/data/{ds}/meta.json')) for ds in DSS}
iou = lambda r: r[:, 0].sum() / max(r[:, 1].sum(), 1) * 100

def holm(ps):
    ps = np.asarray(ps, float); m = len(ps); o = np.argsort(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * ps[i]); adj[i] = min(run, 1.0)
    return adj

def rows(sub, ds, proto, arm):
    out = {}
    for f in range(5):
        z = np.load(f'{ROOT}/results/{sub}/{ds}_{proto}_f{f}_s0.npz', allow_pickle=True)
        j = z['arms'].tolist().index(arm)
        for st, r in zip(z['stems'].tolist(), z['rows'][:, j]):
            out[st] = (r[0], r[1])
    return out

def boot(a, b, grp, seed):
    """identical resampling to rev_pub.py (same seed -> same intervals); adds SE and normal p."""
    rng = np.random.default_rng(seed)
    d = iou(a) - iou(b)
    ug, inv = np.unique(grp, return_inverse=True)
    order = np.argsort(inv); bd = np.searchsorted(inv[order], np.arange(len(ug) + 1))
    idx = [order[bd[g]:bd[g + 1]] for g in range(len(ug))]
    bs = np.empty(NB)
    for k in range(NB):
        pick = np.concatenate([idx[g] for g in rng.integers(0, len(ug), len(ug))])
        bs[k] = iou(a[pick]) - iou(b[pick])
    lo95, hi95, lo90, hi90 = np.percentile(bs, [2.5, 97.5, 5, 95])
    se = bs.std(ddof=1)
    return dict(d=float(d), ci95=[float(lo95), float(hi95)], ci90=[float(lo90), float(hi90)], se=float(se),
                p=float(2 * norm.sf(abs(d) / se)) if se > 0 else 0.0, n_groups=int(len(ug)), n_images=int(len(a)))

def main():
    D = json.load(open(os.path.join(PS, 'paper_data_unet.json'), encoding='utf-8'))
    RP = json.load(open(os.path.join(PS, 'rev_pub.json'), encoding='utf-8'))
    P = D['pub']
    R = {'groups': {ds: dict(n_images=len(META[ds]), n_groups=len({v['group'] for v in META[ds].values()}),
                             per_fold=np.bincount([v['fold'] for v in META[ds].values()], minlength=5).tolist(),
                             groups_per_fold=[len({v['group'] for v in META[ds].values() if v['fold'] == f}) for f in range(5)])
                   for ds in DSS},
         'F1_sr_bic': {}, 'F2_sr_best': {}, 'F3_info_gain': {}, 'F4_cost': {}, 'equiv': {}, 'seeds_fold0': D['seeds']}
    for m in ('sir', 'ldm'):
        for fam, key in (('F1_sr_bic', 'd_bic'), ('F2_sr_best', 'd_cls')):
            ps = []
            for ds in DSS:
                for s in (2, 3):
                    b = P[f'main.{m}.{ds}.x{s}'][key]
                    e = dict(d=b['d'], lo=b['lo'], hi=b['hi'], p=b['p'], p_holm_stored=b['p_holm'], n_groups=R['groups'][ds]['n_groups'])
                    if key == 'd_cls':
                        e['best_nonlearned'] = P[f'main.{m}.{ds}.x{s}']['cls']
                    R[fam][f'{m}.{ds}.x{s}'] = e; ps.append(b['p'])
            adj = holm(ps)
            for k, a in zip([k for k in R[fam] if k.startswith(m + '.')], adj):
                R[fam][k]['p_holm'] = float(a)
    for m in ('sir', 'ldm'):
        n = SRS.index(m)
        for ds in DSS:
            H = {a: rows('unet_pub', ds, 'hr', a) for a in ['bic2', 'bic3', f'{m}2', f'{m}3']}
            st = sorted(H['bic2']); g = np.array([META[ds][x]['group'] for x in st])
            A = lambda Dd: np.array([Dd[x] for x in st])
            for s in (2, 3):
                br = rows('unet', ds, f'bic{s}', f'bic{s}'); sr = rows('unet', ds, f'{m}{s}', f'{m}{s}')
                sd = 1000 * s + 10 * DSS.index(ds) + n
                a = boot(A(sr), A(br), g, sd); b = boot(A(H[f'{m}{s}']), A(br), g, sd + 100000)
                old = RP['retrain'][f'{m}.{ds}.x{s}']
                for new, o in ((a, old['A']), (b, old['B'])):
                    assert np.allclose(new['ci95'], o['ci95'], atol=1e-6) and abs(new['d'] - o['d']) < 1e-6, (m, ds, s)
                    new['p_boot_stored'] = o['p_boot']
                a['iou'] = old['iou']
                R['F3_info_gain'][f'{m}.{ds}.x{s}'] = a; R['F4_cost'][f'{m}.{ds}.x{s}'] = b
                print(m, ds, s, 'A', round(a['d'], 2), a['ci95'], 'p', a['p'], 'B', round(b['d'], 2), b['ci95'], flush=True)
        for fam in ('F3_info_gain', 'F4_cost'):
            keys = [k for k in R[fam] if k.startswith(m + '.')]
            for k, a in zip(keys, holm([R[fam][k]['p'] for k in keys])):
                R[fam][k]['p_holm'] = float(a)
    for fam in ('F3_info_gain', 'F4_cost'):
        for m in ('sir', 'ldm'):
            for s in (2, 3):
                keys = [f'{m}.{ds}.x{s}' for ds in DSS]
                R['equiv'][f'{fam}.{m}.x{s}'] = {str(mg): dict(
                    n_equiv=int(sum(R[fam][k]['ci90'][0] > -mg and R[fam][k]['ci90'][1] < mg for k in keys)),
                    not_equiv=[DSN[k.split('.')[1]] for k in keys if not (R[fam][k]['ci90'][0] > -mg and R[fam][k]['ci90'][1] < mg)])
                    for mg in MARGINS}
    json.dump(R, open(os.path.join(OUT, 'c3_stats.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)

    L = ['# C3 tables (auto-generated by c3_stats.py)\n']
    L.append('## Groups (resampling unit = source photograph / original image)\n')
    L.append('| Dataset | images | groups | images per fold | groups per fold |\n|---|---|---|---|---|')
    for ds in DSS:
        g = R['groups'][ds]; L.append(f"| {DSN[ds]} | {g['n_images']} | {g['n_groups']} | {'/'.join(map(str, g['per_fold']))} | {'/'.join(map(str, g['groups_per_fold']))} |")
    fmt_p = lambda p: '<1e-10' if p < 1e-10 else f'{p:.2e}' if p < 1e-3 else f'{p:.3f}'
    for fam, title in (('F1_sr_bic', 'F1 SR - bicubic (HR-trained U-Net)'), ('F2_sr_best', 'F2 SR - best non-learned upsampler'),
                       ('F3_info_gain', 'F3 information gain (SR-retrained - bicubic-retrained)'), ('F4_cost', 'F4 retraining gap (HR-trained+SR - bicubic-retrained)')):
        L.append(f'\n## {title}\n')
        hdr = '| Model | Dataset | Scale | groups | diff | 95% CI | 90% CI | p | Holm p (12) |' + (' best NL |' if fam == 'F2_sr_best' else '') + '\n|---|---|---|---|---|---|---|---|---|' + ('---|' if fam == 'F2_sr_best' else '')
        L.append(hdr)
        for m in ('sir', 'ldm'):
            for ds in DSS:
                for s in (2, 3):
                    e = R[fam][f'{m}.{ds}.x{s}']
                    lo, hi = (e['lo'], e['hi']) if 'lo' in e else e['ci95']
                    c90 = f"[{e['ci90'][0]:+.2f}, {e['ci90'][1]:+.2f}]" if 'ci90' in e else '--'
                    row = f"| {MN[m]} | {DSN[ds]} | x{s} | {e['n_groups']} | {e['d']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {c90} | {fmt_p(e['p'])} | {fmt_p(e['p_holm'])} |"
                    if fam == 'F2_sr_best':
                        row += f" {e['best_nonlearned']} |"
                    L.append(row)
    L.append('\n## Equivalence sensitivity (90% CI inside +-margin; 6 datasets per row)\n')
    L.append('| Family | Model | Scale | margin 1 | 1.5 | 2 | 3 |\n|---|---|---|---|---|---|---|')
    for fam in ('F3_info_gain', 'F4_cost'):
        for m in ('sir', 'ldm'):
            for s in (2, 3):
                e = R['equiv'][f'{fam}.{m}.x{s}']
                cells = [f"{e[str(mg)]['n_equiv']}/6" + (f" (not: {', '.join(e[str(mg)]['not_equiv'])})" if e[str(mg)]['not_equiv'] else '') for mg in MARGINS]
                L.append(f"| {fam} | {MN[m]} | x{s} | " + ' | '.join(cells) + ' |')
    L.append('\n## Fold-0 seed check (SR - bicubic, SwinIR-S, seeds 0/1/2)\n')
    L.append('| Dataset | Scale | s0 | s1 | s2 | same sign |\n|---|---|---|---|---|---|')
    for ds in DSS:
        for s in (2, 3):
            v = D['seeds'][f'{ds}.x{s}']
            L.append(f"| {DSN[ds]} | x{s} | {v[0]:+.2f} | {v[1]:+.2f} | {v[2]:+.2f} | {'yes' if (all(x > 0 for x in v) or all(x < 0 for x in v)) else 'no'} |")
    open(os.path.join(OUT, 'c3_tables.md'), 'w', encoding='utf-8').write('\n'.join(L))
    print('->', OUT)

if __name__ == '__main__':
    main()
