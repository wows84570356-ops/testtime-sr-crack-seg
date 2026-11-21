"""c2_audit.py — dataset audit, CPU only, reads only existing data and per-image results.
 1. per-fold image / group / crack-free counts (data/<DS>/meta.json; crack-free = fewer than 20 crack pixels, gmed None)
 2. near-duplicate check across folds on the HR images used in the experiment:
      pHash (32x32 grayscale, DCT, 8x8 low-frequency block, median threshold -> 64 bits) on every HR image;
      candidate pairs with Hamming distance <= 10; confirmed with the normalised cross-correlation (NCC) of 32x32
      thumbnails (>= 0.95 = near-duplicate, >= 0.90 = similar).  Pairs are classed as cross-fold / same-fold-other-group
      / same-group.
 3. sensitivity of the Ozgenel and QRCD IoU to the retained 15% crack-free tiles: IoU recomputed on crack tiles only
    (results/unet_pub/<DS>_hr_f*_s0.npz rows [I, U]).
Writes out/c2_audit.json and c2_audit.md.
"""
import os
RESULTS_ROOT = os.environ.get('TTSR_RESULTS_ROOT', 'TTSR_RESULTS_ROOT-not-set')
PAPER_SRC = os.environ.get('TTSR_PAPER_SRC', 'TTSR_PAPER_SRC-not-set')
import json, os, glob
import numpy as np, cv2

ROOT = RESULTS_ROOT + r''
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'supplementary'); os.makedirs(OUT, exist_ok=True)
DSS = ['OZ', 'YCD', 'ST', 'C5', 'DC', 'QR']
DSN = {'OZ': 'Ozgenel', 'YCD': 'YCD', 'ST': 'SteelCrack', 'C5': 'Crack500', 'DC': 'DeepCrack', 'QR': 'QRCD'}
HAM = 10

def phash_thumb(path):
    a = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    t = cv2.resize(a, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(t)[:8, :8].ravel()
    bits = dct > np.median(dct)
    h = np.uint64(0)
    for b in bits:
        h = (h << np.uint64(1)) | np.uint64(bool(b))
    t = (t - t.mean()) / (t.std() + 1e-6)
    return h, t

def popcount(x):
    x = x.astype(np.uint64); c = np.zeros(x.shape, np.int32)
    for _ in range(64):
        c += (x & np.uint64(1)).astype(np.int32); x >>= np.uint64(1)
    return c

def iou(r):
    return r[:, 0].sum() / max(r[:, 1].sum(), 1) * 100

def main():
    R = {}
    for ds in DSS:
        meta = json.load(open(f'{ROOT}/data/{ds}/meta.json'))
        stems = sorted(meta)
        fold = np.array([meta[s]['fold'] for s in stems]); grp = np.array([meta[s]['group'] for s in stems])
        empty = np.array([meta[s]['gmed'] is None for s in stems])
        r = dict(n_images=len(stems), n_groups=len(set(grp)),
                 per_fold_images=np.bincount(fold, minlength=5).tolist(),
                 per_fold_groups=[len(set(grp[fold == f])) for f in range(5)],
                 per_fold_crackfree=[int((empty & (fold == f)).sum()) for f in range(5)], n_crackfree=int(empty.sum()))
        H, T = [], []
        for s in stems:
            h, t = phash_thumb(f'{ROOT}/data/{ds}/hr/{s}.png'); H.append(h); T.append(t)
        H = np.array(H, np.uint64); T = np.stack(T)
        pairs = []
        for i in range(len(stems) - 1):
            d = popcount(H[i] ^ H[i + 1:])
            for j in np.nonzero(d <= HAM)[0]:
                j = i + 1 + j
                ncc = float((T[i] * T[j]).mean())
                pairs.append((stems[i], stems[j], int(d[j - i - 1]), ncc,
                              'same_group' if grp[i] == grp[j] else ('cross_fold' if fold[i] != fold[j] else 'same_fold_other_group')))
        def cnt(cls, ncc_min, ham_max=HAM):
            return int(sum(p[4] == cls and p[3] >= ncc_min and p[2] <= ham_max for p in pairs))
        r['near_dup'] = {cls: dict(ham10_ncc95=cnt(cls, 0.95), ham10_ncc90=cnt(cls, 0.90), ham4_any=cnt(cls, -1, 4), ham10_any=cnt(cls, -1))
                         for cls in ('cross_fold', 'same_fold_other_group', 'same_group')}
        cf = sorted([p for p in pairs if p[4] == 'cross_fold'], key=lambda p: -p[3])
        r['cross_fold_examples'] = [dict(a=p[0], b=p[1], hamming=p[2], ncc=round(p[3], 3)) for p in cf[:15]]
        r['cross_fold_images_involved_ncc95'] = len({x for p in cf if p[3] >= 0.95 for x in p[:2]})
        if ds in ('OZ', 'QR'):
            rows, arms, st2 = [], None, []
            for f in range(5):
                z = np.load(f'{ROOT}/results/unet_pub/{ds}_hr_f{f}_s0.npz', allow_pickle=True)
                arms = z['arms'].tolist(); rows.append(z['rows']); st2 += z['stems'].tolist()
            rows = np.concatenate(rows); keep = np.array([meta[s]['gmed'] is not None for s in st2])
            sens = {}
            for s in (2, 3):
                for a in (f'bic{s}', f'usm{s}', f'sir{s}', f'ldm{s}', 'hr'):
                    j = arms.index(a); sens[f'x{s}.{a}'] = dict(all=iou(rows[:, j]), crack_only=iou(rows[keep][:, j]))
                for a in (f'sir{s}', f'ldm{s}'):
                    sens[f'x{s}.{a}-bic{s}'] = dict(all=sens[f'x{s}.{a}']['all'] - sens[f'x{s}.bic{s}']['all'],
                                                   crack_only=sens[f'x{s}.{a}']['crack_only'] - sens[f'x{s}.bic{s}']['crack_only'])
            r['crackfree_sensitivity'] = dict(n_all=int(len(st2)), n_crack_only=int(keep.sum()), values=sens)
        R[ds] = r
        print(ds, r['n_images'], r['near_dup'], flush=True)
    json.dump(R, open(os.path.join(OUT, 'c2_audit.json'), 'w'), indent=1, default=float)
    L = ['# C2 audit (auto-generated by c2_audit.py)\n', '## Per-fold counts\n',
         '| Dataset | images | groups | images per fold | groups per fold | crack-free tiles per fold |\n|---|---|---|---|---|---|']
    for ds in DSS:
        r = R[ds]
        L.append(f"| {DSN[ds]} | {r['n_images']} | {r['n_groups']} | {'/'.join(map(str, r['per_fold_images']))} | {'/'.join(map(str, r['per_fold_groups']))} | {'/'.join(map(str, r['per_fold_crackfree']))} |")
    L.append('\n## Near-duplicate pairs (pHash Hamming <= 10; NCC of 32x32 thumbnails)\n')
    L.append('| Dataset | class | Ham<=10 & NCC>=0.95 | Ham<=10 & NCC>=0.90 | Ham<=4 | Ham<=10 |\n|---|---|---|---|---|---|')
    for ds in DSS:
        for cls, v in R[ds]['near_dup'].items():
            L.append(f"| {DSN[ds]} | {cls} | {v['ham10_ncc95']} | {v['ham10_ncc90']} | {v['ham4_any']} | {v['ham10_any']} |")
    L.append('\n## Cross-fold examples (highest NCC first)\n')
    for ds in DSS:
        for e in R[ds]['cross_fold_examples'][:8]:
            L.append(f"- {DSN[ds]}: {e['a']} ~ {e['b']} (Hamming {e['hamming']}, NCC {e['ncc']})")
    L.append('\n## Crack-free tile sensitivity (IoU, all tiles vs crack tiles only)\n')
    for ds in ('OZ', 'QR'):
        c = R[ds]['crackfree_sensitivity']
        L.append(f"\n{DSN[ds]}: n_all {c['n_all']}, crack tiles {c['n_crack_only']}\n\n| arm | all tiles | crack only | diff |\n|---|---|---|---|")
        for k, v in c['values'].items():
            L.append(f"| {k} | {v['all']:.2f} | {v['crack_only']:.2f} | {v['crack_only'] - v['all']:+.2f} |")
    open(os.path.join(OUT, 'c2_audit.md'), 'w', encoding='utf-8').write('\n'.join(L))
    print('->', OUT)

if __name__ == '__main__':
    main()
