"""Fine-tune a non-blind SR model on the LSU degradation (used for the 15-30 m fine-tuning test of the paper).

1) Build LR/HR pairs from the segmenter training tiles (CPU):
    python scripts/finetune_sr_uav.py pairs --tiles <tile folder>/train/img --pairs <pair folder>
   HR = each 576x576 training tile (3-10 m). For each tile a random stream is seeded with the CRC32 of the file name;
   for each scale s (2, 3) the LR image takes one of two branches with probability 0.5:
     blur branch: PIL bicubic downsampling by s -> Gaussian blur, sigma ~ U(0.4, 0.8) LR pixels (anisotropic with
                  probability 0.3: 7x7 kernel, sigma scaled by U(0.7, 1.3) per axis, random angle) -> Gaussian noise,
                  sigma ~ U(0, 2) -> JPEG, integer quality 70-95;
     ISP branch:  PIL bicubic downsampling by s -> non-local-means denoising, h ~ U(4, 8) -> unsharp masking,
                  amount ~ U(0.3, 1.0), Gaussian sigma 1.0 -> JPEG, integer quality 70-95.
   Output: <pairs>/gt/<name>.png and <pairs>/real{2,3}/<name>.png.

2) Fine-tune (GPU):
    python scripts/finetune_sr_uav.py finetune --pairs <pair folder> --scale 2 \
        --builder my_sr.py:build --init-ckpt <official weights> --out ft/model_x2
   The SR model is not included: FUNCTION(scale, checkpoint) in FILE.py must return the torch module with the given
   weights loaded, mapping (B, 3, h, w) in [0, 1] to (B, 3, scale*h, scale*w).
   5,000 iterations, batch 4, HR patch 192x192 (LR patch 192/s), random 90-degree rotations and horizontal flips;
   loss L1 + 0.1 x L1 of the 2-D FFT (real and imaginary parts); AdamW, lr 1e-4 with cosine decay to 1e-6,
   betas (0.9, 0.99), no weight decay; EMA of the weights with decay 0.999; seed 0.
   Output: <out>/last.pth = {'params_ema': state_dict} (used for inference); <out>/ckpt.pth every 250 iterations
   (the run resumes from it).
"""
import argparse
import copy
import io
import json
import math
import os
import random
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import uav_core as U


def _jpeg(lr, rng):
    buf = io.BytesIO()
    Image.fromarray(np.clip(lr, 0, 255).round().astype(np.uint8)).save(buf, 'JPEG', quality=rng.randint(70, 95))
    return Image.open(io.BytesIO(buf.getvalue())).convert('RGB')


def blur_deg(hr, s, rng):
    lr = np.asarray(hr.resize((hr.width // s, hr.height // s), Image.BICUBIC), np.float32)
    sg = rng.uniform(0.4, 0.8)
    if rng.random() < 0.3:
        sx, sy, th = sg * rng.uniform(0.7, 1.3), sg * rng.uniform(0.7, 1.3), rng.uniform(0, 180)
        k = 7
        ax = np.arange(k) - k // 2
        X, Y = np.meshgrid(ax, ax)
        c, si = np.cos(np.deg2rad(th)), np.sin(np.deg2rad(th))
        xr, yr = c * X + si * Y, -si * X + c * Y
        ker = np.exp(-(xr ** 2 / (2 * sx ** 2) + yr ** 2 / (2 * sy ** 2)))
        ker /= ker.sum()
        lr = cv2.filter2D(lr, -1, ker, borderType=cv2.BORDER_REFLECT)
    else:
        lr = cv2.GaussianBlur(lr, (0, 0), sg, borderType=cv2.BORDER_REFLECT)
    lr = lr + np.random.default_rng(rng.randrange(2 ** 31)).normal(0, rng.uniform(0, 2), lr.shape)
    return _jpeg(lr, rng)


def isp_deg(hr, s, rng):
    lr = np.asarray(hr.resize((hr.width // s, hr.height // s), Image.BICUBIC))
    h = rng.uniform(4, 8)
    d = cv2.fastNlMeansDenoisingColored(np.ascontiguousarray(lr), None, h, h, 5, 15).astype(np.float32)
    d = d + rng.uniform(0.3, 1.0) * (d - cv2.GaussianBlur(d, (0, 0), 1.0))
    return _jpeg(d, rng)


def cmd_pairs(a):
    src, out = Path(a.tiles), Path(a.pairs)
    names = sorted(p.name for p in src.glob('*.png'))
    if a.limit:
        names = names[:a.limit]
    for d in ('gt', 'real2', 'real3'):
        (out / d).mkdir(parents=True, exist_ok=True)
    for f in names:
        if (out / 'real3' / f).exists():
            continue
        hr = Image.open(src / f).convert('RGB')
        hr.save(out / 'gt' / f)
        rng = random.Random(zlib.crc32(f.encode()))
        for s in (2, 3):
            (isp_deg if rng.random() < 0.5 else blur_deg)(hr, s, rng).save(out / f'real{s}' / f)
    print('pairs', len(names), flush=True)


def cmd_finetune(a):
    import torch
    import torch.nn.functional as F
    out, P, s = Path(a.out), Path(a.pairs), a.scale
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'done.json').exists():
        print('already done', out)
        return
    names = sorted(p.name for p in (P / 'gt').glob('*.png'))
    lq = a.patch // s

    def ld(d, f):
        return np.asarray(Image.open(P / d / f).convert('RGB'), np.float32) / 255

    def batch():
        xs, ys = [], []
        for f in random.sample(names, a.batch):
            hr, lr = ld('gt', f), ld(f'real{s}', f)
            i, j = random.randrange(0, lr.shape[0] - lq + 1), random.randrange(0, lr.shape[1] - lq + 1)
            l, h = lr[i:i + lq, j:j + lq], hr[i * s:(i + lq) * s, j * s:(j + lq) * s]
            k = random.randrange(4)
            l, h = np.rot90(l, k), np.rot90(h, k)
            if random.random() < 0.5:
                l, h = l[:, ::-1], h[:, ::-1]
            xs.append(l.copy()); ys.append(h.copy())

        def t(v):
            return torch.from_numpy(np.stack(v)).permute(0, 3, 1, 2).cuda()
        return t(xs), t(ys)

    seed = a.seed
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    net = U.build_sr(a.builder, s, a.init_ckpt).cuda().train()
    ema = copy.deepcopy(net).eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0, betas=(0.9, 0.99))
    it0 = 0
    if (out / 'ckpt.pth').exists():
        ck = torch.load(out / 'ckpt.pth', map_location='cpu', weights_only=False)
        net.load_state_dict(ck['net']); ema.load_state_dict(ck['ema']); opt.load_state_dict(ck['opt']); it0 = ck['iter']
        random.seed(seed * 100000 + it0); np.random.seed(seed * 100000 + it0)
    t0 = time.time()
    for it in range(it0 + 1, a.iters + 1):
        for g in opt.param_groups:
            g['lr'] = a.lr_min + (a.lr - a.lr_min) * 0.5 * (1 + math.cos(math.pi * it / a.iters))
        x, y = batch()
        o = net(x)[..., :y.shape[-2], :y.shape[-1]]
        loss = F.l1_loss(o, y) + 0.1 * F.l1_loss(torch.view_as_real(torch.fft.rfft2(o)), torch.view_as_real(torch.fft.rfft2(y)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.mul_(0.999).add_(pn, alpha=0.001)
        if it % a.save_every == 0 or it == a.iters:
            torch.save({'net': net.state_dict(), 'ema': ema.state_dict(), 'opt': opt.state_dict(), 'iter': it}, out / 'ckpt.pth.tmp')
            os.replace(out / 'ckpt.pth.tmp', out / 'ckpt.pth')
            print(f'it {it}/{a.iters} loss {loss.item():.4f}', flush=True)
    torch.save({'params_ema': ema.state_dict()}, out / 'last.pth')
    json.dump({'iters': a.iters, 'time_s': time.time() - t0}, open(out / 'done.json', 'w'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('pairs')
    p.add_argument('--tiles', required=True, help='folder of HR training tiles (train/img of train_unet_uav.py tiles)')
    p.add_argument('--pairs', required=True)
    p.add_argument('--limit', type=int, default=0, help='only the first N tiles (for testing)')
    f = sub.add_parser('finetune')
    f.add_argument('--pairs', required=True)
    f.add_argument('--scale', type=int, required=True, choices=(2, 3))
    f.add_argument('--builder', required=True, help='FILE.py:FUNCTION returning the SR module for (scale, checkpoint)')
    f.add_argument('--init-ckpt', required=True, help='weights the fine-tuning starts from (passed to the builder)')
    f.add_argument('--out', required=True)
    f.add_argument('--iters', type=int, default=5000)
    f.add_argument('--batch', type=int, default=4)
    f.add_argument('--patch', type=int, default=192, help='HR patch size')
    f.add_argument('--lr', type=float, default=1e-4)
    f.add_argument('--lr-min', type=float, default=1e-6)
    f.add_argument('--save-every', type=int, default=250)
    f.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    {'pairs': cmd_pairs, 'finetune': cmd_finetune}[a.cmd](a)


if __name__ == '__main__':
    main()
