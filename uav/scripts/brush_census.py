"""Annotation band width of every original LSU UAV mask (no tiling, no resizing) -> data/brush_census.csv.

    python scripts/brush_census.py --data-root <LSU dataset folder> --split-csv <official split csv> [--workers 8]

<LSU dataset folder>/<group>/Images/<image_id>.jpg and <group>/Masks/<image_id>.png, with group = uav_<alt>_Meter.
The split csv is the one distributed with the dataset (columns image_id, group, split, split_chunk_size).
Per image: source (photo = EXIF camera make present; video frame = no EXIF), size, EXIF 35 mm-equivalent focal length,
number of mask values, and the median and quartiles of w = 2*DT - 1 at the skeleton pixels of the mask (DT: Euclidean
distance transform, OpenCV DIST_L2 with a 5x5 mask; skeleton: skimage skeletonize).
"""
import argparse
import csv
import re
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

ROOT = Path(__file__).resolve().parent.parent


def one(args):
    root, r = args
    g, sid = r['group'], r['image_id']
    im = Image.open(Path(root) / g / 'Images' / f'{sid}.jpg')
    ex = im.getexif()
    cam = (str(ex.get(271, '')).strip() + ' ' + str(ex.get(272, '')).strip()).strip()
    try:
        f35 = (im._getexif() or {}).get(41989)
    except Exception:
        f35 = None
    raw = np.array(Image.open(Path(root) / g / 'Masks' / f'{sid}.png'))
    m = raw > 0
    if m.ndim == 3:
        m = m.any(-1)
    out = [sid, int(re.match(r'uav_(\d+)_', g).group(1)), r['split'], r['run_id'], 'photo' if cam else 'video_frame',
           cam or 'none (no EXIF)', im.size[0], im.size[1], f35 or '', int(np.unique(raw).size), 0, '', '', '']
    if m.sum():
        sk = skeletonize(m)
        dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
        w = 2 * dt[sk] - 1
        out[10:] = [int(sk.sum()), float(np.median(w)), float(np.percentile(w, 25)), float(np.percentile(w, 75))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--split-csv', required=True)
    ap.add_argument('--out', default=str(ROOT / 'data' / 'brush_census.csv'))
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.split_csv, encoding='utf-8')) if r['group'].startswith('uav_')]
    for g in {r['group'] for r in rows}:
        rs = sorted([r for r in rows if r['group'] == g], key=lambda r: r['image_id'])
        cs = int(rs[0]['split_chunk_size'])
        for i, r in enumerate(rs):
            r['run_id'] = f'{g}#{i // cs}'
    rows = [r for r in rows if re.match(r'uav_\d+_Meter$', r['group'])]
    rows.sort(key=lambda r: (r['group'], r['image_id']))
    with Pool(a.workers) as p:
        res = p.map(one, [(a.data_root, r) for r in rows], chunksize=4)
    with open(a.out, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(['image_id', 'altitude_m', 'official_split', 'run_id', 'source', 'camera_exif', 'width_px', 'height_px',
                    'focal_35mm_exif', 'mask_values', 'skeleton_px', 'width_median_px', 'width_q1_px', 'width_q3_px'])
        w.writerows(res)
    print('images', len(res), '| masks with more than two values', sum(r[9] > 2 for r in res))


if __name__ == '__main__':
    main()
