"""Data preparation and fold assignment (clean port of the preparation used for the paper; CPU only).

Produces, for each dataset, <out>/<DS>/{hr,mask,lr2,lr3,lrd2,lrd3}/<image>.png and <out>/<DS>/meta.json
(image -> fold, source_group, gt_median_width_px, height, width).  The released folds/<Dataset>_folds.csv files were
exported from these meta files, so re-running this script on the original downloads reproduces the fold assignment.

Rules (identical for all datasets)
  * images are centre-cropped to a multiple of 12 so that x2 and x3 downsampling give integer sizes
  * LR = PIL bicubic resize with anti-aliasing (Image.BICUBIC) by 1/2 and 1/3
  * degraded LR (lrd) = LR -> Gaussian blur sigma 0.6 LR px -> Gaussian noise sigma 2/255 (seeded by the image name)
    -> JPEG quality 85 (PIL)
  * five folds; each image is tested exactly once; the fold unit is the source photograph (see per-dataset rules)
Per-dataset rules
  Ozgenel  : 458 photographs 4032x3024 (rgb/, BW/). Area-average downscale by 4, tiles of 252x252; tiles with >= 20 crack
             pixels are kept, plus crack-free tiles whose md5(name) hash < 0.15 (about 15%). Folds = 5 contiguous blocks
             of the sorted photograph list; group = photograph.
  YCD      : train + test images merged, centre crop, images shorter than 228 px dropped; folds = 5 contiguous blocks of
             the sorted list; group = image.
  SteelCrack: Train/Validation/Test merged (name prefixed by split), 512 -> 504 centre crop; folds = blocks; group = image.
  Crack500 : official 640x360 crops (traincrop/valcrop/testcrop), names seen twice kept once; group = source photograph
             (name without the crop offsets); fold = md5(group) mod 5.
  DeepCrack: train_img + test_img merged (ten training images sharing names with distinct test images dropped);
             folds = blocks; group = image.
  QRCD     : 128 photographs 3024x3024 (train/image, train/label); area-average downscale by 4, 252x252 tiles, same
             retention rule as Ozgenel with hash of 'QR'+name; folds = blocks of the numerically sorted list; group = photo.

Usage: python prepare_data.py --root <folder with the original downloads> --out <output folder> [OZ YCD ST C5 DC QR]
The folder layout under --root is given in SOURCES.md.
"""
from __future__ import annotations

import argparse, hashlib, io, json, os, re
import numpy as np
import cv2
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

T = 252


def rd(p, flag):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), flag)


def wr(p, a):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    cv2.imencode('.png', a)[1].tofile(p)


def h01(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16) / 16 ** 32


def median_width(b):
    if b.sum() < 20:
        return None
    sk = skeletonize(b)
    w = 2 * ndi.distance_transform_edt(b)[sk] - 1
    return float(np.median(w)) if len(w) else None


def degrade(lr_rgb, stem):
    a = cv2.GaussianBlur(lr_rgb.astype(np.float32), (0, 0), 0.6)
    rng = np.random.default_rng(int(hashlib.md5(stem.encode()).hexdigest()[:8], 16))
    a = np.clip(a + rng.normal(0, 2.0, a.shape), 0, 255).round().astype(np.uint8)
    buf = io.BytesIO(); Image.fromarray(a).save(buf, 'JPEG', quality=85)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert('RGB'))


def ccrop(a, m=12):
    h, w = a.shape[:2]; H, W = h // m * m, w // m * m
    y, x = (h - H) // 2, (w - W) // 2
    return a[y:y + H, x:x + W]


def blocks(n, k=5):
    return [min(i * k // n, k - 1) for i in range(n)]


def emit(out, ds, stem, img_bgr, mask, fold, group):
    h, w = mask.shape
    assert h % 12 == 0 and w % 12 == 0
    wr(f'{out}/{ds}/hr/{stem}.png', img_bgr); wr(f'{out}/{ds}/mask/{stem}.png', mask)
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    for s in (2, 3):
        lr = np.asarray(pil.resize((w // s, h // s), Image.BICUBIC))
        wr(f'{out}/{ds}/lr{s}/{stem}.png', cv2.cvtColor(lr, cv2.COLOR_RGB2BGR))
        wr(f'{out}/{ds}/lrd{s}/{stem}.png', cv2.cvtColor(degrade(lr, stem), cv2.COLOR_RGB2BGR))
    return stem, dict(fold=int(fold), group=group, gmed=median_width(mask > 127), h=h, w=w)


def tiles(out, ds, img, mask, group, fold, hash_prefix=''):
    """area-average downscale by 4, then 252x252 tiles with the retention rule"""
    h, w = mask.shape
    im4 = cv2.resize(img, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    m4 = cv2.resize((mask > 127).astype(np.float32), (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    m4 = ((m4 >= 0.5) * 255).astype(np.uint8)
    res = []
    for y in range(0, m4.shape[0] - T + 1, T):
        for x in range(0, m4.shape[1] - T + 1, T):
            mm = m4[y:y + T, x:x + T]; stem = f'{group}_{y}_{x}'
            if (mm > 0).sum() < 20 and h01(hash_prefix + stem) > 0.15:
                continue
            res.append(emit(out, ds, stem, im4[y:y + T, x:x + T], mm, fold, group))
    return res


def simple(out, ds, pi, pm, stem, fold, group, minside):
    im = rd(pi, cv2.IMREAD_COLOR); m = rd(pm, cv2.IMREAD_GRAYSCALE)
    if im is None or m is None or im.shape[:2] != m.shape or min(m.shape) < minside:
        return []
    m = ((m > 127) * 255).astype(np.uint8)
    if (m > 0).sum() < 20:
        return []
    return [emit(out, ds, stem, ccrop(im), ccrop(m), fold, group)]


def run(ds, root, out):
    meta = {}
    if ds == 'OZ':
        b = os.path.join(root, 'concreteCrackSegmentationDataset')
        fs = sorted(os.listdir(os.path.join(b, 'rgb')))
        for f, fold in zip(fs, blocks(len(fs))):
            im = rd(os.path.join(b, 'rgb', f), 1); m = rd(os.path.join(b, 'BW', f), 0)
            if im is None or m is None or im.shape[:2] != m.shape:
                continue
            meta.update(dict(tiles(out, ds, im, m, os.path.splitext(f)[0], fold)))
    elif ds == 'QR':
        b = os.path.join(root, 'QRCD', 'Qingyuan_Road dataset (QRCD)', 'train')
        fs = sorted(os.listdir(os.path.join(b, 'image')), key=lambda f: int(os.path.splitext(f)[0]) if os.path.splitext(f)[0].isdigit() else 0)
        for f, fold in zip(fs, blocks(len(fs))):
            g = os.path.splitext(f)[0]
            im = rd(os.path.join(b, 'image', f), 1); m = rd(os.path.join(b, 'label', g + '.png'), 0)
            if im is None or m is None or im.shape[:2] != m.shape:
                continue
            meta.update(dict(tiles(out, ds, im, m, g, fold, hash_prefix='QR')))
    elif ds in ('YCD', 'DC'):
        if ds == 'YCD':
            b = os.path.join(root, 'YCD', 'YCD_crack_dataset')
            pairs = ((f'{b}/train/image', f'{b}/train/label'), (f'{b}/test/test_img', f'{b}/test/test_lab'))
        else:
            b = os.path.join(root, 'DeepCrack')
            pairs = ((f'{b}/train_img', f'{b}/train_lab'), (f'{b}/test_img', f'{b}/test_lab'))
        items = []
        for di, dm in pairs:
            ms = {os.path.splitext(f)[0]: f for f in os.listdir(dm)}
            items += [(os.path.splitext(f)[0], os.path.join(di, f), os.path.join(dm, ms[os.path.splitext(f)[0]])) for f in os.listdir(di) if os.path.splitext(f)[0] in ms]
        items.sort()
        for (st, pi, pm), fold in zip(items, blocks(len(items))):
            meta.update(dict(simple(out, ds, pi, pm, st, fold, st, 228)))
    elif ds == 'ST':
        b = os.path.join(root, 'SteelCrack'); items = []
        for sp in ('Train', 'Validation', 'Test'):
            for f in sorted(os.listdir(f'{b}/{sp}/images')):
                if os.path.exists(f'{b}/{sp}/masks/{f}'):
                    items.append((f'{sp}_{os.path.splitext(f)[0]}', f'{b}/{sp}/images/{f}', f'{b}/{sp}/masks/{f}'))
        for (st, pi, pm), fold in zip(items, blocks(len(items))):
            meta.update(dict(simple(out, ds, pi, pm, st, fold, st, 504)))
    elif ds == 'C5':
        b = os.path.join(root, 'pavement_fyang', 'pavement crack datasets', 'CRACK500'); seen = set()
        for sp in ('traincrop', 'valcrop', 'testcrop'):
            for f in sorted(os.listdir(f'{b}/{sp}')):
                if not f.lower().endswith('.jpg'):
                    continue
                st = os.path.splitext(f)[0]
                if st in seen:
                    continue
                seen.add(st); g = re.sub(r'_\d+_\d+$', '', st)
                meta.update(dict(simple(out, ds, f'{b}/{sp}/{f}', f'{b}/{sp}/{st}.png', st, int(hashlib.md5(g.encode()).hexdigest(), 16) % 5, g, 228)))
    os.makedirs(f'{out}/{ds}', exist_ok=True)
    json.dump(meta, open(f'{out}/{ds}/meta.json', 'w'))
    print(ds, len(meta), 'images, folds', np.bincount([m['fold'] for m in meta.values()], minlength=5).tolist(), 'groups', len({m['group'] for m in meta.values()}))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('datasets', nargs='*', default=['OZ', 'YCD', 'ST', 'C5', 'DC', 'QR'])
    a = ap.parse_args()
    for ds in a.datasets:
        run(ds, a.root, a.out)
