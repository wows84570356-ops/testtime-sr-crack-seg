"""Train the UAV segmenter (U-Net, ResNet-34 encoder) on 576x576 tiles of the 3-10 m LSU training images.

1) Cut the tiles (CPU):
    python scripts/train_unet_uav.py tiles --data-root <LSU folder> --split-csv <official split csv> --tiles <tile folder>
   Train and validation images of the 3, 6, and 10 m groups are cut into non-overlapping 576x576 tiles (top-left
   grid; remainders discarded). Training keeps all tiles with crack pixels plus up to the same number of crack-free
   tiles (at least two per image), chosen with random.seed(0) in the order of the split file; validation keeps all
   tiles. Tiles are written as <tiles>/{train,val}/{img,mask}/<image_id>_<y>_<x>.png (352 images, 7,115 training tiles).
   --list-only prints the training tile names without writing images.

2) Train one seed (GPU):
    python scripts/train_unet_uav.py train --tiles <tile folder> --seed 0 --out runs/seed0
   8,000 iterations of batch 8 with gradients accumulated over 2 iterations; AdamW (lr 3e-4, weight decay 1e-2),
   500 warm-up iterations then cosine decay to 5% of the peak; gradient clipping at 1.0; bfloat16 autocast;
   random 90-degree rotations and horizontal flips; loss BCE + Dice. The checkpoint after the last iteration
   (<out>/last.pt, {'model': state_dict}) is the one used in the paper; validation IoU is only printed.
   The run resumes from <out>/last.pt. Seeds 0, 1, 2 were used.
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import uav_core as U

GROUPS = {'uav_3_Meter', 'uav_6_Meter', 'uav_10_Meter'}


def cmd_tiles(a):
    random.seed(0)
    rows = [r for r in U.read_split(a.split_csv) if r['group'] in GROUPS]
    out = Path(a.tiles)
    n_train = 0
    names = []
    for r in rows:
        g, sid, split = r['group'], r['image_id'], r['split']
        if split not in ('train', 'val'):
            continue
        img = U.read_rgb(Path(a.data_root) / g / 'Images' / f'{sid}.jpg')
        m = U.read_mask(Path(a.data_root) / g / 'Masks' / f'{sid}.png')
        assert img.size[::-1] == m.shape, sid
        pos, neg = [], []
        for y, x in U.grid(*img.size):
            (pos if m[y:y + U.T, x:x + U.T].any() else neg).append((y, x))
        if split == 'train':
            random.shuffle(neg)
            keep = pos + neg[:max(len(pos), 2)]
        else:
            keep = pos + neg
        if split == 'train':
            n_train += len(keep)
            names += [f'{sid}_{y}_{x}' for y, x in keep]
        if a.list_only:
            continue
        for d in ('img', 'mask'):
            (out / split / d).mkdir(parents=True, exist_ok=True)
        for y, x in keep:
            img.crop((x, y, x + U.T, y + U.T)).save(out / split / 'img' / f'{sid}_{y}_{x}.png')
            Image.fromarray((m[y:y + U.T, x:x + U.T] * 255).astype(np.uint8)).save(out / split / 'mask' / f'{sid}_{y}_{x}.png')
    if a.list_only:
        print('\n'.join(sorted(names)))
    print('training images', len({n.rsplit('_', 2)[0] for n in names}), '| training tiles', n_train, flush=True)


class Tiles(torch.utils.data.Dataset):
    def __init__(self, root, train=False, seed=0):
        self.img, self.mask = Path(root) / 'img', Path(root) / 'mask'
        self.stems = sorted(p.stem for p in self.img.glob('*.png'))
        self.train, self.rng = train, random.Random(seed)

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        st = self.stems[i]
        img = np.asarray(Image.open(self.img / f'{st}.png').convert('RGB'))
        m = (np.asarray(Image.open(self.mask / f'{st}.png')) > 127).astype(np.float32)
        if self.train:
            k = self.rng.randrange(4)
            img, m = np.rot90(img, k), np.rot90(m, k)
            if self.rng.random() < 0.5:
                img, m = img[:, ::-1], m[:, ::-1]
        return U.norm(img), torch.from_numpy(m[None].copy())


def loss_fn(logits, m):
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * m).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + m.sum((1, 2, 3)) + 1)
    return F.binary_cross_entropy_with_logits(logits, m) + dice.mean()


def cmd_train(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'done.json').exists():
        print('already done', out)
        return
    seed = a.seed
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tr = Tiles(Path(a.tiles) / 'train', train=True, seed=seed)
    va = Tiles(Path(a.tiles) / 'val')
    tl = torch.utils.data.DataLoader(tr, batch_size=a.batch, shuffle=True, drop_last=True, num_workers=a.workers,
                                     pin_memory=True, persistent_workers=a.workers > 0)
    vl = torch.utils.data.DataLoader(va, batch_size=8, num_workers=min(2, a.workers))
    net = U.UNet(pretrained=True).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-2)

    def lr_at(it):
        if it < a.warmup:
            return a.lr * (it + 1) / a.warmup
        t = (it - a.warmup) / max(a.iters - a.warmup, 1)
        return a.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t)))

    it = 0
    if (out / 'last.pt').exists():
        ck = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
        net.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); it = ck['iter']
        random.seed(seed * 1000 + it); torch.manual_seed(seed * 1000 + it)
        print('resumed at', it, flush=True)
    print(f'train tiles {len(tr)} | val tiles {len(va)} | iterations {a.iters}', flush=True)
    t0, skipped = time.time(), 0
    net.train(); opt.zero_grad(set_to_none=True)
    while it < a.iters:
        for x, m in tl:
            if it >= a.iters:
                break
            for g in opt.param_groups:
                g['lr'] = lr_at(it)
            x, m = x.cuda(non_blocking=True), m.cuda(non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o = net(x)
            loss = loss_fn(o.float(), m)
            if not torch.isfinite(loss):
                skipped += 1; opt.zero_grad(set_to_none=True)
            else:
                (loss / a.accum).backward()
                if (it + 1) % a.accum == 0:
                    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    if torch.isfinite(gn):
                        opt.step()
                    else:
                        skipped += 1
                    opt.zero_grad(set_to_none=True)
            it += 1
            if it % 100 == 0:
                print(f'it {it}/{a.iters} loss {float(loss):.4f} skipped {skipped}', flush=True)
            if it % a.save_every == 0 or it == a.iters:
                net.eval(); I = Un = 0
                with torch.no_grad():
                    for xv, mv in vl:
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            p = torch.sigmoid(net(xv.cuda()).float()) > 0.5
                        g = mv.cuda() > 0.5
                        I += int((p & g).sum()); Un += int((p | g).sum())
                net.train()
                print(f'  [val] it {it} crack IoU {I / max(Un, 1):.4f}', flush=True)
                torch.save({'model': net.state_dict(), 'opt': opt.state_dict(), 'iter': it}, out / 'last.pt.tmp')
                os.replace(out / 'last.pt.tmp', out / 'last.pt')
    json.dump({'iters': a.iters, 'time_s': time.time() - t0, 'skipped': skipped}, open(out / 'done.json', 'w'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('tiles')
    t.add_argument('--data-root', required=True)
    t.add_argument('--split-csv', required=True)
    t.add_argument('--tiles', default='tiles_uav')
    t.add_argument('--list-only', action='store_true')
    r = sub.add_parser('train')
    r.add_argument('--tiles', required=True)
    r.add_argument('--seed', type=int, required=True)
    r.add_argument('--out', required=True)
    r.add_argument('--iters', type=int, default=8000)
    r.add_argument('--batch', type=int, default=8)
    r.add_argument('--accum', type=int, default=2)
    r.add_argument('--lr', type=float, default=3e-4)
    r.add_argument('--warmup', type=int, default=500)
    r.add_argument('--save-every', type=int, default=2000)
    r.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    {'tiles': cmd_tiles, 'train': cmd_train}[a.cmd](a)


if __name__ == '__main__':
    main()
