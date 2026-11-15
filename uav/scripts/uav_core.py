"""Shared code for the UAV (LSU) training, inference, and SR fine-tuning scripts.

- U-Net with a ResNet-34 encoder (the segmenter of the paper).
- Image reading and normalization, the 576x576 region grid, and the consecutive runs of the official split.
- Component counts and skeleton coverage (definitions in SETTINGS_UAV.md).
- Loading of an external SR model given as "file.py:function" plus a checkpoint path.
"""
import csv
import importlib.util
import re
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

T = 576
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class UNet(nn.Module):
    """U-Net decoder on a torchvision ResNet-34 encoder; one output channel (crack logit)."""

    def __init__(self, pretrained=True):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.e0 = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.e1, self.e2, self.e3, self.e4 = r.layer1, r.layer2, r.layer3, r.layer4

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))
        self.d4, self.d3, self.d2, self.d1, self.d0 = blk(768, 256), blk(384, 128), blk(192, 64), blk(128, 64), blk(64, 32)
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        def up(t, r):
            return F.interpolate(t, size=r.shape[-2:], mode='bilinear', align_corners=False)
        c0 = self.e0(x)
        c1 = self.e1(self.pool(c0))
        c2 = self.e2(c1)
        c3 = self.e3(c2)
        c4 = self.e4(c3)
        d = self.d4(torch.cat([up(c4, c3), c3], 1))
        d = self.d3(torch.cat([up(d, c2), c2], 1))
        d = self.d2(torch.cat([up(d, c1), c1], 1))
        d = self.d1(torch.cat([up(d, c0), c0], 1))
        d = self.d0(F.interpolate(d, size=x.shape[-2:], mode='bilinear', align_corners=False))
        return self.head(d)


def load_unet(path, device='cuda'):
    """Loads a checkpoint written by train_unet_uav.py ({'model': state_dict}); a 'net.' key prefix is accepted."""
    sd = torch.load(path, map_location='cpu', weights_only=False)
    sd = sd.get('model', sd)
    sd = {k[4:] if k.startswith('net.') else k: v for k, v in sd.items()}
    net = UNet(pretrained=False)
    net.load_state_dict(sd, strict=True)
    return net.to(device).eval()


def norm(rgb):
    """uint8 HxWx3 RGB -> normalized float tensor 3xHxW."""
    return torch.from_numpy(((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy())


def read_rgb(path):
    """Images are decoded with PIL (the tiles of the paper were cut from PIL-decoded images)."""
    return Image.open(path).convert('RGB')


def read_mask(path):
    return np.array(Image.open(path)) > 0


def grid(w, h, t=T):
    """Top-left corners (y, x) of the non-overlapping t x t regions; the right and bottom remainders are discarded."""
    return [(y, x) for y in range(0, h - t + 1, t) for x in range(0, w - t + 1, t)]


def read_split(path):
    """Official split csv -> list of rows with an added 'run_id' (<group>#<chunk index>)."""
    rows = [r for r in csv.DictReader(open(path, encoding='utf-8'))]
    for g in {r['group'] for r in rows}:
        rs = sorted([r for r in rows if r['group'] == g], key=lambda r: r['image_id'])
        cs = int(rs[0]['split_chunk_size'])
        for i, r in enumerate(rs):
            r['run_id'] = f'{g}#{i // cs}'
    return rows


def altitude(group):
    m = re.match(r'uav_(\d+)_Meter$', group)
    return int(m.group(1)) if m else None


def component_counts(p, g, min_area=50):
    """p, g: bool arrays of one region. Returns (gt components, detected gt components, predicted components of at
    least min_area pixels, those overlapping the ground truth). A component is detected / true on any overlap."""
    ng, lg = cv2.connectedComponents(g.astype(np.uint8))
    npc, lp, st, _ = cv2.connectedComponentsWithStats(p.astype(np.uint8))
    gh = len(np.unique(lg[p & (lg > 0)]))
    keep = st[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    hit = np.zeros(npc, bool)
    hit[np.unique(lp[g & (lp > 0)])] = True
    return ng - 1, gh, int(keep.sum()), int((keep & hit).sum())


def skeleton_coverage(p, sk):
    """sk: (N, 2) ground-truth skeleton points. Returns (N, points within 2 px of p, points within 5 px of p)."""
    if len(sk) == 0:
        return 0, 0, 0
    dt = cv2.distanceTransform((~p).astype(np.uint8), cv2.DIST_L2, 5)
    v = dt[sk[:, 0], sk[:, 1]]
    return len(sk), int((v <= 2).sum()), int((v <= 5).sum())


def load_function(spec):
    """'path/to/file.py:function' -> the function object."""
    file, fn = spec.rsplit(':', 1)
    mod_spec = importlib.util.spec_from_file_location(Path(file).stem, file)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return getattr(mod, fn)


def build_sr(spec, scale, ckpt):
    """Calls the user's builder: function(scale, ckpt) -> torch.nn.Module that maps a float RGB batch in [0, 1]
    (B, 3, h, w) to (B, 3, scale*h, scale*w). No SR model code is distributed with this package."""
    return load_function(spec)(scale, ckpt)
