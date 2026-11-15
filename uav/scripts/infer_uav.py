"""Segment UAV test images with native, bicubic, and SR inputs and write per-image component counts.

    python scripts/infer_uav.py --data-root <LSU folder> --split-csv <official split csv> \
        --unet runs/seed0/last.pt runs/seed1/last.pt runs/seed2/last.pt \
        [--images UAV_50m__000123 ...] [--scales 2 3] \
        [--sr swinir_s 2 my_sr.py:build weights_x2.pth --sr swinir_s 3 my_sr.py:build weights_x3.pth] \
        [--sr-tiles dmnet 2 <folder of SR sub-tiles>] --out counts.csv

Pipeline (as in the paper):
1. Each test image is cut into non-overlapping 576x576 regions (top-left grid; remainders discarded).
2. Native input: the region itself.
3. Upsampled inputs at scale s: the region is split into s x s sub-tiles of (576/s)^2; each sub-tile is upsampled to
   576x576 by PIL bicubic or by an SR model, and the SR output is rounded to 8 bits.
4. Every 576x576 input is segmented by the U-Net (bfloat16 autocast, sigmoid). The s x s probability maps are
   average-pooled by s and stitched back, so every input is scored on the native 576x576 grid.
5. Threshold 0.5 (the probability rounded to 8 bits is >= 128). Counts per region are summed per image.

Output columns are those of data/counts_component.csv. The --unet checkpoints are numbered as seeds 0, 1, 2 in order.
SR models are not included: --sr NAME SCALE FILE.py:FUNCTION CHECKPOINT calls FUNCTION(SCALE, CHECKPOINT), which must
return a torch module mapping (B, 3, h, w) in [0, 1] to (B, 3, SCALE*h, SCALE*w). Alternatively, --sr-tiles
NAME SCALE DIR reads precomputed SR sub-tiles named <image_id>_<y>_<x>__<i>_<j>.png (576x576).
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.morphology import skeletonize

import uav_core as U

COLS = ['image_id', 'seed', 'input', 'scale', 'gt_components', 'gt_detected', 'pred_components', 'pred_true', 'false_alarms',
        'skeleton_points', 'skeleton_within_2px', 'skeleton_within_5px']


def sr_upsample(net, subs, s):
    """subs: list of PIL sub-tiles -> list of uint8 arrays (576x576x3). Inputs reflection-padded to a multiple of 8."""
    x = torch.from_numpy(np.stack([np.asarray(t, np.float32) / 255 for t in subs])).permute(0, 3, 1, 2).cuda()
    h, w = x.shape[-2:]
    ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode='reflect')
    with torch.no_grad():
        y = net(x).float().clamp_(0, 1)[..., :h * s, :w * s]
    return list((y.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8))


@torch.no_grad()
def segment(net, xs, batch):
    out = []
    for i in range(0, len(xs), batch):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out.append(torch.sigmoid(net(xs[i:i + batch].cuda()).float()))
    return torch.cat(out)[:, 0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-root', required=True, help='folder with <group>/Images/<id>.jpg and <group>/Masks/<id>.png')
    ap.add_argument('--split-csv', required=True)
    ap.add_argument('--unet', nargs='+', required=True)
    ap.add_argument('--images', nargs='*', help='image ids (default: all test images at 15-100 m)')
    ap.add_argument('--scales', nargs='*', type=int, default=[2, 3])
    ap.add_argument('--sr', nargs=4, action='append', default=[], metavar=('NAME', 'SCALE', 'FILE.py:FUNCTION', 'CHECKPOINT'))
    ap.add_argument('--sr-tiles', nargs=3, action='append', default=[], metavar=('NAME', 'SCALE', 'DIR'))
    ap.add_argument('--native-tiles', help='optional folder of pre-cut native regions <image_id>_<y>_<x>.png, used instead of '
                    'cropping the decoded JPEG (JPEG decoders of different library versions differ by a few gray levels)')
    ap.add_argument('--no-bicubic', action='store_true', help='skip the bicubic inputs')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--max-gpu-gb', type=float, default=4.0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_gpu_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    rows = [r for r in U.read_split(a.split_csv) if U.altitude(r['group']) and r['split'] == 'test' and U.altitude(r['group']) >= 15]
    if a.images:
        rows = [r for r in rows if r['image_id'] in set(a.images)]
        missing = set(a.images) - {r['image_id'] for r in rows}
        assert not missing, f'not official 15-100 m test images: {sorted(missing)}'
    nets = [U.load_unet(p) for p in a.unet]

    extra = [(name, int(s), 'sr', U.build_sr(builder, int(s), ck).cuda().eval()) for name, s, builder, ck in a.sr] + \
            [(name, int(s), 'tiles', Path(d)) for name, s, d in a.sr_tiles]
    inputs = [('native', 1, 'native', None)]
    for s in a.scales:
        inputs += ([] if a.no_bicubic else [('bicubic', s, 'bicubic', None)]) + [e for e in extra if e[1] == s]

    with open(a.out, 'w', newline='', encoding='utf-8') as fh:
        wr = csv.writer(fh, lineterminator='\n')
        wr.writerow(COLS)
        for r in sorted(rows, key=lambda r: r['image_id']):
            sid, g = r['image_id'], r['group']
            img = U.read_rgb(Path(a.data_root) / g / 'Images' / f'{sid}.jpg')
            mask = U.read_mask(Path(a.data_root) / g / 'Masks' / f'{sid}.png')
            assert img.size[::-1] == mask.shape, sid
            acc = defaultdict(lambda: np.zeros(8, np.int64))
            for (y, x) in U.grid(*img.size):
                if a.native_tiles:
                    tile = Image.open(Path(a.native_tiles) / f'{sid}_{y}_{x}.png').convert('RGB')
                else:
                    tile = img.crop((x, y, x + U.T, y + U.T))
                gt = mask[y:y + U.T, x:x + U.T]
                sk = np.argwhere(skeletonize(gt))
                arrs = []
                for name, s, kind, h in inputs:
                    if kind == 'native':
                        arrs.append(np.asarray(tile))
                        continue
                    t = U.T // s
                    subs = [tile.crop((j * t, i * t, j * t + t, i * t + t)) for i in range(s) for j in range(s)]
                    if kind == 'bicubic':
                        arrs += [np.asarray(q.resize((U.T, U.T), Image.BICUBIC)) for q in subs]
                    elif kind == 'sr':
                        arrs += sr_upsample(h, subs, s)
                    else:
                        arrs += [np.asarray(Image.open(h / f'{sid}_{y}_{x}__{i}_{j}.png').convert('RGB')) for i in range(s) for j in range(s)]
                xs = torch.stack([U.norm(q) for q in arrs])
                for seed, net in enumerate(nets):
                    pa = segment(net, xs, a.batch)
                    o = 0
                    for name, s, kind, h in inputs:
                        p = pa[o:o + s * s]
                        o += s * s
                        if s > 1:
                            t = U.T // s
                            p = F.avg_pool2d(p[:, None], s)[:, 0].view(s, s, t, t).permute(0, 2, 1, 3).reshape(U.T, U.T)
                        else:
                            p = p[0]
                        pred = (p * 255).round().cpu().numpy() >= 128
                        gc, gh, pc, ph = U.component_counts(pred, gt)
                        acc[(seed, name, s)] += np.array([gc, gh, pc, ph, pc - ph, *U.skeleton_coverage(pred, sk)])
            for (seed, name, s), c in sorted(acc.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
                wr.writerow([sid, seed, name, s, *c.tolist()])
            fh.flush()
            print(sid, 'regions', len(U.grid(*img.size)), flush=True)
    print('peak GPU memory %.2f GB' % (torch.cuda.max_memory_allocated() / 2 ** 30))


if __name__ == '__main__':
    main()
