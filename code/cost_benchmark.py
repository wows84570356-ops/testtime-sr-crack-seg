"""Computational-cost measurement (Table 8 of the paper; results in code/cost/e4_cost_*.json).

Settings: HR output 504x504 (SteelCrack native size); LR input 252x252 at x2 and 168x168 at x3; batch 1; fp32.
  parameters : trainable + non-trainable, in millions
  MACs       : torch.utils.flop_counter.FlopCounterMode FLOPs / 2 (aten conv / matmul operators only; custom CUDA
               kernels such as the dynamic depthwise convolution of DMNet are not counted, and this is stated)
  GPU latency: median of 50 runs after 10 warm-up runs, cuda.synchronize before and after, ms
  peak memory: torch.cuda.max_memory_allocated during inference (including the input), MiB
  CPU latency: median of 5 runs after 1 warm-up run (default torch threads), ms; non-learned upsamplers (PIL) on the CPU
  U-Net      : as in evaluation, reflect-padded to a multiple of 32 (512x512) with horizontal-flip TTA (two forward passes)
  pipeline   : upsampling followed by the U-Net, executed once in sequence (non-learned upsampling on the CPU, U-Net on
               the GPU; SR and U-Net both on the GPU)
The measurement helpers below are model-agnostic; build the models with the official code of each SR method (see
SOURCES.md) and pass a forward function.  Example at the bottom measures the U-Net of train_unet.py.
"""
import statistics
import time

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

HR = 504
LRS = {2: 252, 3: 168}


def nparams(m):
    return sum(p.numel() for p in m.parameters())


def macs(fn):
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            fn()
    return fc.get_total_flops() / 2


def gpu_time(fn, warm=10, rep=50):
    with torch.no_grad():
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(rep):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


def peak_mem(fn):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with torch.no_grad():
        fn()
        torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2 ** 20


def cpu_time(fn, warm=1, rep=5):
    with torch.no_grad():
        for _ in range(warm):
            fn()
        ts = []
        for _ in range(rep):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


def unet_fwd(net, x):
    """Padding and flip-TTA of the evaluation."""
    import torch.nn.functional as F
    h, w = x.shape[-2:]
    H, W = (h + 31) // 32 * 32, (w + 31) // 32 * 32
    x = F.pad(x, (0, W - w, 0, H - h), mode='reflect')
    return net(x) + torch.flip(net(torch.flip(x, [-1])), [-1])


def measure_model(name, build, inp_hw, fwd=None, cpu=True, note=''):
    fwd = fwd or (lambda m, x: m(x))
    m = build().float().eval()
    r = {'model': name, 'params_M': nparams(m) / 1e6, 'input': f'{inp_hw[0]}x{inp_hw[1]}', 'note': note}
    xc = torch.rand(1, 3, *inp_hw)
    if cpu:
        r['cpu_ms'] = cpu_time(lambda: fwd(m, xc))
    m = m.cuda()
    xg = xc.cuda()
    r['GMACs'] = macs(lambda: fwd(m, xg)) / 1e9
    r['gpu_ms'] = gpu_time(lambda: fwd(m, xg))
    r['peak_MiB'] = peak_mem(lambda: fwd(m, xg))
    r['fps'] = 1000 / r['gpu_ms']
    return r, m


def nonlearned(kind, s):
    """bicubic / Lanczos / unsharp-mask upsampling with PIL on the CPU, median of 50 runs after 3 warm-up runs."""
    from PIL import Image, ImageFilter
    lr = Image.fromarray((np.random.rand(LRS[s], LRS[s], 3) * 255).astype(np.uint8))

    def f():
        up = lr.resize((HR, HR), Image.LANCZOS if kind == 'lanczos' else Image.BICUBIC)
        if kind == 'unsharp':
            up = up.filter(ImageFilter.UnsharpMask(radius=s, percent=100, threshold=0))
        return np.asarray(up)
    for _ in range(3):
        f()
    t = []
    for _ in range(50):
        t0 = time.perf_counter()
        f()
        t.append((time.perf_counter() - t0) * 1000)
    return {'model': kind, 'scale': s, 'params_M': 0, 'GMACs': None, 'input': f'{LRS[s]}x{LRS[s]}',
            'cpu_ms': statistics.median(t), 'gpu_ms': None, 'peak_MiB': None, 'note': 'PIL on CPU, as in evaluation'}, f


if __name__ == '__main__':
    import json
    import sys
    sys.path.insert(0, '.')
    from train_unet import UNet
    torch.backends.cudnn.benchmark = True
    r, unet = measure_model('U-Net (ResNet34)', lambda: UNet(), (HR, HR), fwd=unet_fwd, note='padded to 512x512, flip TTA (2 forward passes)')
    rows = [r]
    for s in (2, 3):
        for k in ('bicubic', 'lanczos', 'unsharp'):
            r, f = nonlearned(k, s)
            rows.append(r)

            def pipe(f=f):
                a = f()
                x = torch.from_numpy(a.astype(np.float32) / 255).permute(2, 0, 1)[None].cuda()
                unet_fwd(unet, x)
                torch.cuda.synchronize()
            rows.append({'model': f'{k} + U-Net', 'scale': s, 'pipeline_ms': gpu_time(pipe, warm=3, rep=30), 'note': 'upsampling on CPU, U-Net on GPU'})
    print(json.dumps(rows, indent=1))
