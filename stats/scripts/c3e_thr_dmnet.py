"""c3e_thr_dmnet.py — numbers for Supplementary Tables S31 (threshold 0.5 vs best threshold vs AP) and
S32 (full DMNet results).
Reads only existing per-image results (CPU): results/pub_eval2/rev_unet/<DS>_hr_f{0..4}_s0.npz (S, H, LW, LT; HR-trained U-Net,
seed 0, five folds) and results/rev_usmtest (tuned unsharp mask, same selection rule as Table S4).
All values are recomputed here and asserted against the numbers already in paper_data_unet.json (eval2pub, main, pub)
so that nothing is retyped.  Intervals: group bootstrap (source photographs), 2,000 resamples, percentile 95%.
Writes out/c3e_thr_dmnet.json.
"""
import os
RESULTS_ROOT = os.environ.get('TTSR_RESULTS_ROOT', 'TTSR_RESULTS_ROOT-not-set')
PAPER_SRC = os.environ.get('TTSR_PAPER_SRC', 'TTSR_PAPER_SRC-not-set')
import json, os, sys, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out')
PS = PAPER_SRC + r''
SCR = os.path.join(PS, 'scripts')
spec = importlib.util.spec_from_file_location('rev_eval2_legacy_a', os.path.join(SCR, 'rev_eval2_legacy_a.py'))
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
PUB = RESULTS_ROOT + r'\results\pub_eval2\rev_unet'
DSS = ['OZ', 'YCD', 'ST', 'C5', 'DC', 'QR']
SRM = ['sir', 'ldm']
NB = 2000
J = json.load(open(os.path.join(PS, 'paper_data_unet.json'), encoding='utf-8'))
E2, MAIN, PUBJ = J['eval2pub'], J['main'], J['pub']


def _num(t):
    t = t.replace(r'\textminus{}', '-').replace(r'\textminus', '-').strip()
    import re
    mm = re.search(r'[-+]?\d+(?:\.\d+)?', t)
    return float(mm.group(0)) if mm else None


def parse_tables():
    """printed numbers of the main-text tables tab_width.tex and tab_valid.tex (checked against, not copied)."""
    import re
    TW, TV = {}, {}
    rows = [l for l in open(os.path.join(PS, 'tab_width.tex'), encoding='utf-8').read().splitlines() if r'$\times$' in l and l.rstrip().endswith(r'\\')]
    assert len(rows) == 12, len(rows)
    for i, l in enumerate(rows):
        ds = DSS[i // 2]; l = re.sub(r'\\multirow\{2\}\{\*\}\{(.*?)\}(?= &)', r'\1', l)
        c = [x.strip() for x in l.rstrip(' \\').split('&')]
        assert len(c) == 12, c
        s = int(_num(c[4]))
        hr = (_num(c[1]), _num(c[2]), _num(c[3])) if i % 2 == 0 else TW[ds][2]['hr']
        TW.setdefault(ds, {})[s] = dict(hr=hr, bic=(_num(c[5]), _num(c[8]), _num(c[10])), unsh=(_num(c[6]),), sir=(_num(c[7]), _num(c[9]), _num(c[11])))
    rows = [l for l in open(os.path.join(PS, 'tab_valid.tex'), encoding='utf-8').read().splitlines() if l.rstrip().endswith(r'\\') and l.count('&') == 5 and 'Dataset' not in l and 'multicolumn' not in l]
    assert len(rows) == 6, rows
    for i, l in enumerate(rows):
        c = [x.strip() for x in l.rstrip(' \\').split('&')]
        TV[DSS[i]] = dict(bic2=float(c[1]), sir2=float(c[2]), bic3=float(c[3]), sir3=float(c[4]), hr=float(c[5]))
    return TW, TV


TW, TV = parse_tables()


def load(ds):
    parts = [dict(np.load(f'{PUB}/{ds}_hr_f{f}_s0.npz', allow_pickle=True)) for f in range(5)]
    arms = parts[0]['arms'].tolist()
    assert all(q['arms'].tolist() == arms for q in parts)
    stems = sum([q['stems'].tolist() for q in parts], [])
    cat = lambda k: np.concatenate([q[k] for q in parts])
    return dict(arms=arms, stems=stems, S=cat('S'), H=cat('H'), LW=cat('LW'), LT=cat('LT'),
                grp=np.array([E.META[ds][s]['group'] for s in stems]))


def boot(fn, idx, seed):
    rng = np.random.default_rng(seed)
    bs = np.empty(NB)
    for k in range(NB):
        pick = np.concatenate([idx[g] for g in rng.integers(0, len(idx), len(idx))])
        bs[k] = fn(pick)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    R = {'s31': {}, 's32': {}, 'checks': []}
    for di, ds in enumerate(DSS):
        D = load(ds); m = np.arange(len(D['stems'])); idx = E.groups_idx(D['grp']); A = D['arms']
        U = E.usm_cv('unet', ds); assert U is not None, ds
        for s in (2, 3):
            tu = np.array([U[s]['cv'][x][:2] for x in D['stems']], float)
            tuned_iou = tu[:, 0].sum() / tu[:, 1].sum() * 100
            ib = A.index(f'bic{s}')
            for mo in SRM:
                ia = A.index(f'{mo}{s}'); r = {}
                for q, (met, fn) in enumerate((('iou05', lambda a, pk: E.iou05(D['S'], a, pk)),
                                                ('iou_best', lambda a, pk: E.iou_best(D['H'], a, pk)[0]),
                                                ('ap', lambda a, pk: E.ap(D['H'], a, pk)))):
                    d = fn(ia, m) - fn(ib, m)
                    lo, hi = boot(lambda pk: fn(ia, pk) - fn(ib, pk), idx, 11000 + 1000 * q + 100 * s + 10 * di + SRM.index(mo))
                    ref = E2[ds][f'x{s}.{mo}-bic.{met}']
                    assert abs(d - ref[0]) < 1e-6, (ds, s, mo, met, d, ref)
                    R['checks'].append(dict(ds=ds, s=s, m=mo, met=met, d=d, ci_here=[lo, hi], ci_json_1000=ref[1:]))
                    r[met] = dict(d=float(d), lo=lo, hi=hi)
                r['thr_best'] = dict(bic=E.iou_best(D['H'], ib, m)[1] / 64, sr=E.iou_best(D['H'], ia, m)[1] / 64)
                r['abs'] = {k: dict(iou05=E.iou05(D['S'], a, m), iou_best=E.iou_best(D['H'], a, m)[0], ap=E.ap(D['H'], a, m))
                            for k, a in (('bic', ib), ('sr', ia))}
                for k, a in (('bic', f'bic{s}'), ('sr', f'{mo}{s}')):
                    ref = E2[ds][f'x{s}.{a}.abs'] if k == 'bic' else E2[ds][f'x{s}.{mo}.abs']
                    for met in ('iou_best', 'ap'):
                        assert abs(r['abs'][k][met] - ref[met]) < 1e-6, (ds, s, mo, k, met)
                r['n_groups'] = len(idx); r['n_images'] = len(m)
                R['s31'][f'{mo}.{ds}.x{s}'] = r
            iou = lambda a: E.iou05(D['S'], A.index(a), m)
            a_ = dict(hr=iou('hr'), bic=iou(f'bic{s}'), lan=iou(f'lan{s}'), usm=iou(f'usm{s}'), tuned=float(tuned_iou),
                      sir=iou(f'sir{s}'), ldm=iou(f'ldm{s}'))
            mj = MAIN[f'{ds}.x{s}']
            for k, v in (('hr', mj['hr']), ('bic', mj['bic']), ('lan', mj['lan']), ('usm', mj['usm'])):
                assert abs(a_[k] - v) < 0.01, (ds, s, k, a_[k], v)
            for mo in SRM:
                assert abs(a_[mo] - PUBJ[f'main.{mo}.{ds}.x{s}']['iou']) < 0.01, (ds, s, mo)
            tuned_choices = U[s]['choices']
            il, isr = A.index(f'ldm{s}'), A.index(f'sir{s}')
            f_lb = lambda pk: E.iou05(D['S'], il, pk) - E.iou05(D['S'], ib, pk)
            f_ls = lambda pk: E.iou05(D['S'], il, pk) - E.iou05(D['S'], isr, pk)
            S2 = np.concatenate([D['S'][:, :, :2], tu[:, None, :]], 1); it = S2.shape[1] - 1
            f_lt = lambda pk: E.iou05(S2, il, pk) - E.iou05(S2, it, pk)
            dd = {}
            for key, f, sd in (('ldm_minus_bic', f_lb, 21000), ('ldm_minus_sir', f_ls, 22000), ('ldm_minus_tuned', f_lt, 23000)):
                lo, hi = boot(f, idx, sd + 100 * s + di); dd[key] = dict(d=float(f(m)), lo=lo, hi=hi)
            assert abs(dd['ldm_minus_bic']['d'] - PUBJ[f'main.ldm.{ds}.x{s}']['d_bic']['d']) < 0.01, (ds, s)
            loc = E.local_width(D, s, [f'bic{s}', f'sir{s}', f'ldm{s}', 'hr'])
            b_ = {}
            for k, a in (('bic', f'bic{s}'), ('sir', f'sir{s}'), ('ldm', f'ldm{s}'), ('hr', 'hr')):
                f1, p, rr = E.sk_f1(D['S'], A.index(a), m)
                la = loc[a]; npts = sum(v['n_pts'] for kk, v in la.items() if kk != 'all')
                b_[k] = dict(skr=rr, skp=p, mae=la['all']['mae'], bias=la['all']['bias'], valid=la['all']['n_match'] / npts * 100)
                ref = E2[ds][f'x{s}.{a}.abs'] if k in ('bic', 'hr') else E2[ds][f'x{s}.{k}.abs']
                assert abs(rr - ref['skr']) < 1e-6 and abs(p - ref['skp']) < 1e-6, (ds, s, k)
                refl = E2[ds][f'x{s}.local'][a]['all']
                assert abs(la['all']['mae'] - refl['mae']) < 1e-6 and abs(la['all']['bias'] - refl['bias']) < 1e-6, (ds, s, k)
            tw, tv = TW[ds][s], TV[ds]
            assert abs(b_['hr']['skr'] - tw['hr'][0]) < 0.051 and abs(b_['hr']['mae'] - tw['hr'][1]) < 0.0051 and abs(b_['hr']['bias'] - tw['hr'][2]) < 0.0051, (ds, s, 'hr', b_['hr'], tw['hr'])
            for k in ('bic', 'sir'):
                assert abs(b_[k]['skr'] - tw[k][0]) < 0.051 and abs(b_[k]['mae'] - tw[k][1]) < 0.0051 and abs(b_[k]['bias'] - tw[k][2]) < 0.0051, (ds, s, k, b_[k], tw[k])
                assert abs(b_[k]['valid'] - tv[f'{k}{s}']) < 0.051, (ds, s, k, b_[k]['valid'], tv)
            assert abs(b_['hr']['valid'] - tv['hr']) < 0.051, (ds, s, 'hr', b_['hr']['valid'], tv)
            R['s32'][f'{ds}.x{s}'] = dict(abs=a_, tuned_choices=tuned_choices, diff=dd, width=b_, n_groups=len(idx), n_images=len(m))
        print(ds, 'ok', flush=True)
    json.dump(R, open(os.path.join(OUT, 'c3e_thr_dmnet.json'), 'w'), indent=1)
    print('\nS31: SR - bicubic (d [95% CI]) at 0.5 / best / AP; best thr bic->SR')
    for mo in SRM:
        for ds in DSS:
            for s in (2, 3):
                r = R['s31'][f'{mo}.{ds}.x{s}']
                print(f"{mo} {ds} x{s}: " + '  '.join(f"{k}={r[k]['d']:+.2f} [{r[k]['lo']:+.2f},{r[k]['hi']:+.2f}]" for k in ('iou05', 'iou_best', 'ap'))
                      + f"  thr {r['thr_best']['bic']:.2f}->{r['thr_best']['sr']:.2f}  best-0.5={r['iou_best']['d'] - r['iou05']['d']:+.2f}")
    print('\nS32: DMNet - SwinIR-S IoU, skr diff, mae diff, bias diff')
    for ds in DSS:
        for s in (2, 3):
            r = R['s32'][f'{ds}.x{s}']; w = r['width']
            print(f"{ds} x{s}: ldm-sir {r['diff']['ldm_minus_sir']['d']:+.2f} [{r['diff']['ldm_minus_sir']['lo']:+.2f},{r['diff']['ldm_minus_sir']['hi']:+.2f}]"
                  f"  skr {w['ldm']['skr'] - w['sir']['skr']:+.2f}  mae {w['ldm']['mae'] - w['sir']['mae']:+.3f}  bias {w['ldm']['bias'] - w['sir']['bias']:+.3f}"
                  f"  valid {w['ldm']['valid'] - w['sir']['valid']:+.2f}  tuned={r['abs']['tuned']:.2f} ldm-tuned {r['diff']['ldm_minus_tuned']['d']:+.2f}")


if __name__ == '__main__':
    main()
