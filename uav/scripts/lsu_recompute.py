"""Recompute the LSU (UAV) statistics from the released per-image counts.

    python scripts/lsu_recompute.py [--out results_recomputed]

Writes results_u2.json (per-seed differences, decision rule, run- and image-level bootstrap intervals), results_u3.json
(17 matching configurations), results_u4.json (skeleton coverage), results_u5.json (threshold sweep, false alarms) and
brush_census_summary.json, compares them with the shipped files in ../results, and prints the 50-100 m check.
results_u6.json (same-location width) needs the probability maps and is shipped as computed; its per-image summary is
data/width_same_location_per_image.csv.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

import lsu_common as C

ROOT = C.ROOT


def dump(obj, path):
    json.dump(obj, open(path, 'w', encoding='utf-8'), indent=1, ensure_ascii=False,
              default=lambda o: o.item() if hasattr(o, 'item') else str(o))


def u2(D):
    M = D['M'][:, :, :, C.BASE]
    out = {}
    for name, alts in C.SEL.items():
        sel = np.isin(D['alt'], alts)
        S = M[sel].sum(0)
        R, P = C.rp(S)
        Uc, runs = C.unit_sums(M, sel, D['run'])
        Ui, ims = C.unit_sums(M, sel, D['images'])
        for sc in (2, 3):
            for sr in ('sir', 'ldm'):
                dR, dP = C.deltas(S, sc, sr)
                st = lambda X, sc=sc, sr=sr: np.array([v.mean() for v in C.deltas(X, sc, sr)])
                cc, ci = C.boot(Uc, st), C.boot(Ui, st)
                b, s = C.A[f'bic{sc}'], C.A[f'{sr}{sc}']
                out[f'{name}|x{sc}|{sr}'] = dict(
                    n_images=len(ims), n_chunks=len(runs), n_gt=int(S[0, 0, 0]),
                    native_RP=[float(R[0].mean()), float(P[0].mean())], bic_RP=[float(R[b].mean()), float(P[b].mean())],
                    sr_RP=[float(R[s].mean()), float(P[s].mean())],
                    dR_seeds=dR.round(2).tolist(), dP_seeds=dP.round(2).tolist(), dR_mean=float(dR.mean()), dR_sd=float(dR.std(ddof=1)),
                    dP_mean=float(dP.mean()), dP_sd=float(dP.std(ddof=1)), rule=C.verdict(dR, dP),
                    ci_chunk_dR=None if cc is None else cc[:, 0].round(2).tolist(), ci_chunk_dP=None if cc is None else cc[:, 1].round(2).tolist(),
                    ci_image_dR=None if ci is None else ci[:, 0].round(2).tolist(), ci_image_dP=None if ci is None else ci[:, 1].round(2).tolist())
    return out


def u3(D):
    out = {}
    for name in [f'{a} m' for a in C.ALTS] + list(C.BANDS):
        sel = np.isin(D['alt'], C.SEL[name])
        for sc in (2, 3):
            for sr in ('sir', 'ldm'):
                row = {}
                for ci, c in enumerate(C.CFG):
                    S = D['M'][sel][:, :, :, ci].sum(0)
                    dR, dP = C.deltas(S, sc, sr)
                    R, P = C.rp(S)
                    b, s = C.A[f'bic{sc}'], C.A[f'{sr}{sc}']
                    row[c] = dict(dR=round(float(dR.mean()), 2), dR_sd=round(float(dR.std(ddof=1)), 2), dP=round(float(dP.mean()), 2), rule=C.verdict(dR, dP),
                                  bic_RP=[round(float(R[b].mean()), 1), round(float(P[b].mean()), 1)],
                                  sr_RP=[round(float(R[s].mean()), 1), round(float(P[s].mean()), 1)])
                out[f'{name}|x{sc}|{sr}'] = row
    return out


def u4(D):
    out = {}
    for name, alts in C.SEL.items():
        sel = np.isin(D['alt'], alts)
        S = D['K'][sel].sum(0)
        cov = 100 * S[..., 1:] / np.maximum(S[..., :1], 1)
        d = {'n_skel_px': int(S[0, 0, 0])}
        for a in C.ARMS:
            d[a] = {f'tol{t}': [round(float(cov[C.A[a], :, k].mean()), 2), round(float(cov[C.A[a], :, k].std(ddof=1)), 2)] for k, t in enumerate((2, 5))}
        for sc in (2, 3):
            for sr in ('sir', 'ldm'):
                for k, t in enumerate((2, 5)):
                    dd = cov[C.A[f'{sr}{sc}'], :, k] - cov[C.A[f'bic{sc}'], :, k]
                    dR, _ = C.deltas(D['M'][sel][:, :, :, C.BASE].sum(0), sc, sr)
                    d[f'd_{sr}{sc}_tol{t}'] = dict(mean=round(float(dd.mean()), 2), sd=round(float(dd.std(ddof=1)), 2), seeds=dd.round(2).tolist(),
                                                  dR=round(float(dR.mean()), 2), same_sign=bool(np.sign(dd.mean()) == np.sign(dR.mean())),
                                                  supports=bool(np.sign(dd.mean()) == np.sign(dR.mean()) and abs(dd.mean()) > dd.std(ddof=1)))
        out[name] = d
    return out


def u5(D):
    out = {}
    for name, alts in C.SEL.items():
        sel = np.isin(D['alt'], alts)
        S = D['P'][sel].sum(0)
        R, P = C.rp(S)
        fa = S[..., 2] - S[..., 3]
        nimg = int(sel.sum())
        mpx = D['n_regions'][sel].sum() * 576 * 576 / 1e6
        d = dict(n_images=nimg, megapixels=round(mpx, 1), thr=C.THR)
        for a in C.ARMS:
            d[a] = dict(R=R[C.A[a]].mean(0).round(2).tolist(), P=P[C.A[a]].mean(0).round(2).tolist(),
                        fa_per_image=(fa[C.A[a]].mean(0) / nimg).round(2).tolist(), fa_per_mpx=(fa[C.A[a]].mean(0) / mpx).round(3).tolist())
        for sc in (2, 3):
            for sr in ('sir', 'ldm'):
                b, s = C.A[f'bic{sc}'], C.A[f'{sr}{sc}']
                d[f'dominates_{sr}{sc}'] = [bool((R[s, :, t].mean() > R[b, :, t].mean()) and (P[s, :, t].mean() >= P[b, :, t].mean() - 2)) for t in range(9)]
        out[name] = d
    return out


def brush_summary():
    rows = [r for r in C.read('brush_census.csv') if r['width_median_px']]
    G = collections.defaultdict(list)
    for r in rows:
        src = r['camera_exif'] if r['source'] == 'photo' else f"video {r['width_px']}x{r['height_px']}"
        G[(int(r['altitude_m']), r['source'], src)].append(r)
    out = {}
    for k in sorted(G):
        L = G[k]
        md = np.array([float(r['width_median_px']) for r in L])
        iq = np.array([float(r['width_q3_px']) - float(r['width_q1_px']) for r in L])
        f = [float(r['focal_35mm_exif']) for r in L if r['focal_35mm_exif']]
        gsd = mm = ''
        if f:
            g = k[0] * 36 / (np.median(f) * np.median([int(r['width_px']) for r in L])) * 1000
            gsd, mm = f'{g:.2f}', f'{np.median(md) * g:.0f}'
        out[f'{k[0]}|{k[2]}'] = dict(n=len(L), n_test=sum(r['official_split'] == 'test' for r in L), med=float(np.median(md)),
                                     p10=float(np.percentile(md, 10)), p90=float(np.percentile(md, 90)), within_iqr=float(np.median(iq)), gsd=gsd, mm=mm)
    return out


def compare(a, b, path='', tol=0.011):
    """Numerical comparison of two JSON trees; returns a list of differences larger than tol."""
    bad = []
    if isinstance(a, dict):
        for k in set(a) | set(b):
            if k not in a or k not in b:
                bad.append(f'{path}/{k}: missing')
            else:
                bad += compare(a[k], b[k], f'{path}/{k}', tol)
    elif isinstance(a, list):
        if len(a) != len(b):
            return [f'{path}: length']
        for i, (x, y) in enumerate(zip(a, b)):
            bad += compare(x, y, f'{path}[{i}]', tol)
    elif isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)):
        if abs(a - b) > tol:
            bad.append(f'{path}: {a} vs {b}')
    elif a != b:
        bad.append(f'{path}: {a} vs {b}')
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'results_recomputed'))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    D = C.load()
    print('test images', len(D['images']), '| runs', len(set(D['run'])), '| regions', int(D['n_regions'].sum()))
    res = {'results_u2.json': dict(U2=u2(D)), 'results_u3.json': u3(D), 'results_u4.json': u4(D), 'results_u5.json': u5(D),
           'brush_census_summary.json': brush_summary()}
    for f, obj in res.items():
        dump(obj, out / f)
        ref = json.load(open(ROOT / 'results' / f, encoding='utf-8'))
        if f == 'results_u2.json':
            ref = dict(U2=ref['U2'])
        bad = compare(obj, ref)
        print(f'{f}: {"identical to results/ (within rounding)" if not bad else str(len(bad)) + " differences, e.g. " + "; ".join(bad[:3])}')
    U2 = res['results_u2.json']['U2']
    print('\nSwinIR-S minus bicubic, component recall, 50-100 m (run-level 95% interval, 2,000 resamples):')
    for sc in (2, 3):
        d = U2[f'≥50 m|x{sc}|sir']
        print(f"  x{sc}: dR {d['dR_mean']:+.1f} [{d['ci_chunk_dR'][0]:+.1f}, {d['ci_chunk_dR'][1]:+.1f}] points, "
              f"dP {d['dP_mean']:+.1f} [{d['ci_chunk_dP'][0]:+.1f}, {d['ci_chunk_dP'][1]:+.1f}], runs {d['n_chunks']}, images {d['n_images']}")


if __name__ == '__main__':
    main()
