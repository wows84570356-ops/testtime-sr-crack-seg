"""c3m_fpscan_extra.py — the model-level false-positive scan of Table S29c (same rule as revision_fpscan.py, which wrote
results/revision/e8/fp_scan.json with 170 models) applied to the 40 Özgenel and QRCD models that the scan did not include:
DeepLabV3+ (HR-trained, bicubic- and SR-retrained at x3; results/revision/e1_dlv3mb2) and the augmentation-trained SegFormer
(results/revision/e1_segformer_aug). Share = false-positive pixels on crack-free tiles (no ground-truth pixel) / all false-positive
pixels of the model, under the model's own input (HR-trained: hr; retrained: its upsampled input; augmentation: bic3).
Writes out/c3m_fpscan_extra.json.  CPU only.
"""
import os
RESULTS_ROOT = os.environ.get('TTSR_RESULTS_ROOT', 'TTSR_RESULTS_ROOT-not-set')
PAPER_SRC = os.environ.get('TTSR_PAPER_SRC', 'TTSR_PAPER_SRC-not-set')
import glob, json, os
import numpy as np

ROOT = RESULTS_ROOT + r'\results\revision'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'supplementary')
SRC = [('deeplabv3plus', f'{ROOT}/e1_dlv3mb2'), ('segformer_aug', f'{ROOT}/e1_segformer_aug')]
rows = []
for model, d in SRC:
    for p in sorted(glob.glob(f'{d}/*.npz')):
        b = os.path.basename(p)[:-4]
        parts = b.split('_')
        if len(parts) != 4 or parts[0] not in ('OZ', 'QR'):
            continue
        ds, proto, f, s = parts
        z = np.load(p, allow_pickle=True)
        A = list(z['arms'])
        arm = proto if proto in A else ('bic3' if proto == 'aug' and 'bic3' in A else 'hr')
        assert arm in A, (b, A)
        r = z['rows'][:, A.index(arm)]
        I, U, P, G = r[:, 0], r[:, 1], r[:, 2], r[:, 3]
        fp = P - I; neg = G == 0
        tot = fp.sum()
        rows.append(dict(model=model, run=b, ds=ds, proto=proto, fold=int(f[1:]), seed=int(s[1:]), arm=arm, n=int(len(G)),
                         n_crackfree=int(neg.sum()), iou=float(I.sum() / U.sum() * 100),
                         fp_crackfree_share=round(float(fp[neg].sum() / tot) if tot > 0 else 0.0, 3),
                         crackfree_tiles_fp_gt1000=int((fp[neg] > 1000).sum())))
dl = [r for r in rows if r['model'] == 'deeplabv3plus']; sa = [r for r in rows if r['model'] == 'segformer_aug']
assert {(r['ds'], r['proto'], r['fold']) for r in dl} == {(d, p, f) for d in ('OZ', 'QR') for p in ('hr', 'bic3', 'sir3') for f in range(5)} and len(dl) == 30
assert {(r['ds'], r['proto'], r['fold']) for r in sa} == {(d, 'aug', f) for d in ('OZ', 'QR') for f in range(5)} and len(sa) == 10
json.dump(rows, open(os.path.join(OUT, 'c3m_fpscan_extra.json'), 'w'), indent=1)
for name, g in (('DeepLabV3+', dl), ('augmentation-trained SegFormer', sa)):
    v = np.array([r['fp_crackfree_share'] for r in g]) * 100
    print(f'{name}: {len(v)} models, median {np.median(v):.2f}%, max {v.max():.1f}%, >50%: {(v > 50).sum()}, >20%: {(v > 20).sum()}')
