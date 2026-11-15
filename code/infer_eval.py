"""Inference and per-image evaluation of a trained U-Net on the test fold for every input setting (clean port).

  python infer_eval.py --data <prepared data> --dataset OZ --run runs/OZ_hr_f0_s0 --fold 0 \
      --inputs hr,bicubic_x2,lanczos_x2,unsharp_x2,swinir_s_x2,dmnet_x2,degraded_bicubic_x2,degraded_swinir_s_x2 --out results.csv
Inputs 'bicubic', 'lanczos' and 'unsharp' are computed on the fly from <data>/<DS>/lr<s>/ (or lrd<s>/ for 'degraded_')
with PIL (bicubic / Lanczos resize to the HR size; unsharp = bicubic + PIL UnsharpMask(radius = s, percent 100,
threshold 0)); SR inputs are read from <data>/<DS>/<name>/<image>.png produced beforehand with the official SR code
(see SOURCES.md).  Prediction: ImageNet normalization, reflect padding to a multiple of 32, fp16 autocast, logits of the
image and of its horizontal flip are summed (test-time augmentation), threshold at logit 0 (probability 0.5).
The CSV has the same layout as results/per_image/*.csv (count columns from metrics.image_counts).
"""
from __future__ import annotations

import argparse, csv, json, os
import numpy as np, torch, torch.nn.functional as F
import cv2
from PIL import Image, ImageFilter

from metrics import image_counts
from train_unet import UNet, rd

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_input(data, ds, stem, name, hw):
    if name == 'hr':
        return cv2.cvtColor(rd(f'{data}/{ds}/hr/{stem}.png', 1), cv2.COLOR_BGR2RGB)
    deg = name.startswith('degraded_'); base = name[len('degraded_'):] if deg else name
    kind, s = base.rsplit('_x', 1); s = int(s)
    if kind in ('bicubic', 'lanczos', 'unsharp'):
        lr = Image.open(f"{data}/{ds}/{'lrd' if deg else 'lr'}{s}/{stem}.png").convert('RGB')
        up = lr.resize((hw[1], hw[0]), Image.LANCZOS if kind == 'lanczos' else Image.BICUBIC)
        if kind == 'unsharp':
            up = up.filter(ImageFilter.UnsharpMask(radius=s, percent=100, threshold=0))
        return np.asarray(up)
    return cv2.cvtColor(rd(f'{data}/{ds}/{name}/{stem}.png', 1), cv2.COLOR_BGR2RGB)


@torch.no_grad()
def predict(net, rgb, device):
    h, w = rgb.shape[:2]
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255).to(device)
    x = (x - MEAN.to(device)) / STD.to(device)
    H, W = (h + 31) // 32 * 32, (w + 31) // 32 * 32
    x = F.pad(x, (0, W - w, 0, H - h), mode='reflect')
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
        lg = net(x).float() + torch.flip(net(torch.flip(x, [-1])).float(), [-1])
    return torch.sigmoid(lg / 2)[0, 0, :h, :w].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--dataset', required=True); ap.add_argument('--run', required=True)
    ap.add_argument('--fold', type=int, required=True); ap.add_argument('--inputs', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(); device = torch.device(a.device)
    M = json.load(open(f'{a.data}/{a.dataset}/meta.json'))
    stems = sorted(k for k, v in M.items() if v['fold'] == a.fold)
    net = UNet(pretrained=False).to(device).eval()
    net.load_state_dict(torch.load(os.path.join(a.run, 'last.pt'), map_location='cpu', weights_only=True)['model'])
    proto, fold, seed = os.path.basename(a.run.rstrip('/\\')).split('_')[1:4]
    cols = ['intersection_px', 'union_px', 'pred_px', 'gt_px', 'gt_skeleton_hit_px', 'gt_skeleton_px', 'pred_skeleton_hit_px', 'pred_skeleton_px',
            'width_matched_pts', 'width_err_sum', 'width_abs_err_sum', 'gt_median_width_px']
    new = not os.path.exists(a.out)
    with open(a.out, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['dataset', 'segmenter_training', 'fold', 'seed', 'image', 'input'] + cols)
        for st in stems:
            g = rd(f'{a.data}/{a.dataset}/mask/{st}.png', 0)
            for name in a.inputs.split(','):
                prob = predict(net, load_input(a.data, a.dataset, st, name, (M[st]['h'], M[st]['w'])), device)
                r = image_counts(prob, g)
                w.writerow([a.dataset, proto, int(fold[1:]), int(seed[1:]), st, name] + [r[c] for c in cols])
    print('->', a.out)


if __name__ == '__main__':
    main()
