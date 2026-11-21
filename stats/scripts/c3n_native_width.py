"""c3n_native_width.py — median crack width of Özgenel and QRCD at the native resolution of the source masks, with the
estimator of the data preparation (prep_full.py medw: w = 2d - 1 on the skeleton of the binary mask, median per image), next to the
same per-photograph median after the 4x area downscaling used in the study (mask resized with INTER_AREA, threshold 0.5).
Also the tile-level median of the study (meta.json gmed), which is the value of Table 2.  CPU only.
Writes out/c3n_native_width.json.
"""
import os
RESULTS_ROOT = os.environ.get('TTSR_RESULTS_ROOT', 'TTSR_RESULTS_ROOT-not-set')
PAPER_SRC = os.environ.get('TTSR_PAPER_SRC', 'TTSR_PAPER_SRC-not-set')
import json, os
import numpy as np, cv2
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

FULL = RESULTS_ROOT + r''
R = os.path.dirname(FULL)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'supplementary')
SRC = {'OZ': R + r'\concreteCrackSegmentationDataset\BW',
       'QR': R + r'\QRCD\Qingyuan_Road dataset (QRCD)\train\label'}
if not os.path.isdir(SRC['QR']):
    SRC['QR'] = R + r'\data\QRCD\Qingyuan_Road dataset (QRCD)\train\label'

def medw(b):
    if b.sum() < 20:
        return None
    sk = skeletonize(b)
    w = 2 * ndi.distance_transform_edt(b)[sk] - 1
    return float(np.median(w)) if len(w) else None

res = {}
for ds, d in SRC.items():
    nat, down = [], []
    for f in sorted(os.listdir(d)):
        m = cv2.imdecode(np.fromfile(os.path.join(d, f), np.uint8), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        b = m > 127
        h, w = b.shape
        m4 = cv2.resize(b.astype(np.float32), (w // 4, h // 4), interpolation=cv2.INTER_AREA) >= 0.5
        a, c = medw(b), medw(m4)
        if a is not None and c is not None:
            nat.append(a); down.append(c)
    meta = json.load(open(f'{FULL}/data/{ds}/meta.json'))
    tiles = [v['gmed'] for v in meta.values() if v['gmed'] is not None]
    res[ds] = dict(n_photos=len(nat), native_median=float(np.median(nat)), native_q25_q75=[float(x) for x in np.percentile(nat, [25, 75])],
                   down4_photo_median=float(np.median(down)), tile_median_table2=float(np.median(tiles)), n_tiles=len(tiles),
                   lr_x3_native=float(np.median(nat)) / 3)
    print(ds, res[ds], flush=True)
json.dump(res, open(os.path.join(OUT, 'c3n_native_width.json'), 'w'), indent=1)
