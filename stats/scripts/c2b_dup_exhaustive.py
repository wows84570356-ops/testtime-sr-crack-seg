"""c2b_dup_exhaustive.py — the exhaustive thumbnail comparison of c2_dup_detail.py (all image pairs of different source
groups, NCC of 32x32 grayscale thumbnails >= 0.95, no perceptual-hash pre-selection) for the three datasets c2_dup_detail.py did not
cover: YCD, Crack500, and QRCD.  CPU only.  Writes out/c2b_dup_exhaustive.json.
"""
import os
RESULTS_ROOT = os.environ.get('TTSR_RESULTS_ROOT', 'TTSR_RESULTS_ROOT-not-set')
PAPER_SRC = os.environ.get('TTSR_PAPER_SRC', 'TTSR_PAPER_SRC-not-set')
import json, os
import numpy as np, cv2

ROOT = RESULTS_ROOT + r''
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'supplementary')
R = {}
for ds in ['YCD', 'C5', 'QR']:
    meta = json.load(open(f'{ROOT}/data/{ds}/meta.json'))
    stems = sorted(meta)
    T = []
    for s in stems:
        a = cv2.imdecode(np.fromfile(f'{ROOT}/data/{ds}/hr/{s}.png', np.uint8), cv2.IMREAD_GRAYSCALE)
        t = cv2.resize(a, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        T.append(((t - t.mean()) / (t.std() + 1e-6)).ravel() / 32.0)
    T = np.stack(T)
    fold = np.array([meta[s]['fold'] for s in stems]); grp = np.array([meta[s]['group'] for s in stems])
    pairs = []
    for i in range(len(stems) - 1):
        ncc = T[i + 1:] @ T[i]
        for j in np.nonzero(ncc >= 0.95)[0]:
            j = i + 1 + j
            if grp[i] != grp[j]:
                pairs.append(dict(a=stems[i], b=stems[j], ncc=round(float(ncc[j - i - 1]), 4), cross_fold=bool(fold[i] != fold[j])))
    R[ds] = dict(n_images=len(stems), pairs=pairs, n_cross_fold=sum(p['cross_fold'] for p in pairs))
    print(ds, len(stems), 'pairs', len(pairs), 'cross-fold', R[ds]['n_cross_fold'], flush=True)
json.dump(R, open(os.path.join(OUT, 'c2b_dup_exhaustive.json'), 'w'), indent=1)
