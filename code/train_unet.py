"""U-Net (ResNet34 encoder) training used for every segmenter in the paper (clean port; same hyper-parameters).

  python train_unet.py --data <prepared data folder> --dataset OZ --proto hr --fold 0 --seed 0 --out runs
proto: 'hr'                       HR-trained segmenter (trained on the HR images of the four training folds)
       'bicubic_x3', 'swinir_s_x3', 'dmnet_x2', ...   retrained segmenter: trained on the four training folds
                                   upsampled by that method (LR -> upsampled, same pipeline as at test time)
       'aug'                       augmentation-trained baseline (HR crops with random scale / degradation augmentation)
Settings: 3,000 iterations, batch 16, random 224x224 crops, random 90-degree rotations and horizontal flips,
brightness/contrast jitter (x U[0.8,1.2] + U[-0.08,0.08]), ImageNet mean/std normalization, AdamW (lr 3e-4,
weight decay 1e-2), 200-iteration linear warm-up then cosine decay to 5% of the peak, fp16 autocast with GradScaler,
loss = BCE-with-logits + soft Dice (smoothing 1), encoder initialised from torchvision ResNet34 IMAGENET1K_V1.
Seeds 0 (all folds) and 1, 2 (fold 0) were used in the paper.  SR-upsampled training images are read from
<data>/<DS>/<method>_x<s>/ (produced by the SR inference described in SOURCES.md).
"""
from __future__ import annotations

import argparse, io, json, math, os, random, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F, torchvision
import cv2
from PIL import Image, ImageFilter

ITERS, BATCH, CROP, WARMUP = 3000, 16, 224, 200
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


class UNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        r = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.e0 = nn.Sequential(r.conv1, r.bn1, r.relu); self.pool = r.maxpool
        self.e1, self.e2, self.e3, self.e4 = r.layer1, r.layer2, r.layer3, r.layer4

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))
        self.d4, self.d3, self.d2, self.d1, self.d0 = blk(768, 256), blk(384, 128), blk(192, 64), blk(128, 64), blk(64, 32)
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        up = lambda t, r: F.interpolate(t, size=r.shape[-2:], mode='bilinear', align_corners=False)
        c0 = self.e0(x); c1 = self.e1(self.pool(c0)); c2 = self.e2(c1); c3 = self.e3(c2); c4 = self.e4(c3)
        d = self.d4(torch.cat([up(c4, c3), c3], 1)); d = self.d3(torch.cat([up(d, c2), c2], 1))
        d = self.d2(torch.cat([up(d, c1), c1], 1)); d = self.d1(torch.cat([up(d, c0), c0], 1))
        d = self.d0(F.interpolate(d, size=x.shape[-2:], mode='bilinear', align_corners=False))
        return self.head(d)


def rd(p, flag):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), flag)


def load_input(data, ds, stem, proto, hw):
    """RGB uint8 image for one training protocol."""
    if proto in ('hr', 'aug'):
        return cv2.cvtColor(rd(f'{data}/{ds}/hr/{stem}.png', 1), cv2.COLOR_BGR2RGB)
    kind, s = proto.rsplit('_x', 1); s = int(s)
    if kind in ('bicubic', 'lanczos', 'unsharp'):
        lr = Image.open(f'{data}/{ds}/lr{s}/{stem}.png').convert('RGB')
        up = lr.resize((hw[1], hw[0]), Image.LANCZOS if kind == 'lanczos' else Image.BICUBIC)
        if kind == 'unsharp':
            up = up.filter(ImageFilter.UnsharpMask(radius=s, percent=100, threshold=0))
        return np.asarray(up)
    return cv2.cvtColor(rd(f'{data}/{ds}/{proto}/{stem}.png', 1), cv2.COLOR_BGR2RGB)


def aug_scale_deg(x):
    """augmentation-trained baseline: with p=0.8 downscale by s~U[1,4] (PIL bicubic), then each with p=0.5 Gaussian blur
    sigma~U[0.2,1.2] LR px, Gaussian noise sigma~U[0,4]/255, JPEG q~U[60,95]; upscale back with a random kernel."""
    if random.random() < 0.2:
        return x
    c = x.shape[0]; s = random.uniform(1.0, 4.0); lw = max(8, int(round(c / s)))
    a = np.asarray(Image.fromarray(np.ascontiguousarray(x)).resize((lw, lw), Image.BICUBIC)).astype(np.float32)
    if random.random() < 0.5:
        a = cv2.GaussianBlur(a, (0, 0), random.uniform(0.2, 1.2))
    if random.random() < 0.5:
        a = a + np.random.normal(0, random.uniform(0, 4), a.shape)
    a = np.clip(a, 0, 255).round().astype(np.uint8)
    if random.random() < 0.5:
        buf = io.BytesIO(); Image.fromarray(a).save(buf, 'JPEG', quality=random.randint(60, 95))
        a = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert('RGB'))
    return np.asarray(Image.fromarray(a).resize((c, c), random.choice([Image.BICUBIC, Image.BILINEAR, Image.LANCZOS])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--dataset', required=True); ap.add_argument('--proto', default='hr')
    ap.add_argument('--fold', type=int, required=True); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', default='runs')
    a = ap.parse_args()
    name = f'{a.dataset}_{a.proto}_f{a.fold}_s{a.seed}'; out = os.path.join(a.out, name); os.makedirs(out, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    M = json.load(open(f'{a.data}/{a.dataset}/meta.json'))
    stems = sorted(k for k, v in M.items() if v['fold'] != a.fold)
    X = [load_input(a.data, a.dataset, st, a.proto, (M[st]['h'], M[st]['w'])) for st in stems]
    G = [rd(f'{a.data}/{a.dataset}/mask/{st}.png', 0) > 127 for st in stems]
    net = UNet().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    scaler = torch.amp.GradScaler('cuda')

    def batch():
        xs, ms = [], []
        for _ in range(BATCH):
            i = random.randrange(len(X)); x, m = X[i], G[i]
            h, w = m.shape; y0 = random.randint(0, h - CROP); x0 = random.randint(0, w - CROP)
            x, m = x[y0:y0 + CROP, x0:x0 + CROP], m[y0:y0 + CROP, x0:x0 + CROP]
            if a.proto == 'aug':
                x = aug_scale_deg(x)
            k = random.randrange(4); x, m = np.rot90(x, k), np.rot90(m, k)
            if random.random() < 0.5:
                x, m = x[:, ::-1], m[:, ::-1]
            x = x.astype(np.float32) / 255
            x = x * random.uniform(0.8, 1.2) + random.uniform(-0.08, 0.08)
            xs.append(((np.clip(x, 0, 1) - MEAN) / STD).transpose(2, 0, 1)); ms.append(m[None].astype(np.float32))
        return torch.from_numpy(np.stack(xs).copy()).cuda(), torch.from_numpy(np.stack(ms).copy()).cuda()

    net.train(); t0 = time.time()
    for it in range(ITERS):
        lr = 3e-4 * (min(1.0, (it + 1) / WARMUP) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * it / ITERS))))
        for g in opt.param_groups:
            g['lr'] = lr
        x, m = batch()
        with torch.autocast('cuda', dtype=torch.float16):
            lg = net(x)
        lg = lg.float(); p = torch.sigmoid(lg)
        dice = 1 - (2 * (p * m).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + m.sum((1, 2, 3)) + 1)
        loss = F.binary_cross_entropy_with_logits(lg, m) + dice.mean()
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        if (it + 1) % 100 == 0:
            print(f'{name} it {it + 1}/{ITERS} loss {loss.item():.4f}', flush=True)
    torch.save({'model': net.state_dict(), 'iter': ITERS}, os.path.join(out, 'last.pt'))
    json.dump({'iters': ITERS, 'n_train': len(X), 'time_s': time.time() - t0}, open(os.path.join(out, 'done.json'), 'w'))


if __name__ == '__main__':
    main()
