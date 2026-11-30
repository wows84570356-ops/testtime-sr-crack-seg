"""e4_recheck_1120.py — re-measurement of the SwinIR-S rows of Table 8 with the functions of revision_e4_cost.py
(same GPU, FP32, batch 1, cudnn.benchmark, median of 50 runs after 10 warm-up runs). The original run gave a SwinIR-S x3 pipeline
of 116.5 ms against 84.1 ms + 8.2 ms for its parts. Three repeats of SwinIR-S alone, the U-Net alone, and the pipeline at x2 and x3.
Writes out/e4_recheck_1120.json; the JSON of the original run is not modified.  Run in the environment of the SR models (SOURCES.md).
"""
import os
RESULTS_ROOT = os.environ.get('TTSR_RESULTS_ROOT', 'TTSR_RESULTS_ROOT-not-set')
PAPER_SRC = os.environ.get('TTSR_PAPER_SRC', 'TTSR_PAPER_SRC-not-set')
import json, os, sys
import torch
ROOT = RESULTS_ROOT + r''
sys.path.insert(0, ROOT)
import revision_e4_cost as E
import runner

torch.backends.cudnn.benchmark = True
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'supplementary')
unet = runner.make_unet().float().eval().cuda()
xg = torch.rand(1, 3, E.HR, E.HR).cuda()
R = {'env': {'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0)}, 'runs': []}
for rep in range(3):
    u = E.gpu_time(lambda: E.unet_fwd(unet, xg))
    for s in (2, 3):
        m = runner.build_sr('sir', s).float().eval().cuda()
        lg = torch.rand(1, 3, E.LRS[s], E.LRS[s]).cuda()
        with torch.no_grad():
            out_shape = tuple(m(lg).shape)
        sr = E.gpu_time(lambda: m(lg))
        pipe = E.gpu_time(lambda: E.unet_fwd(unet, m(lg)))
        R['runs'].append(dict(rep=rep, scale=s, sr_out=out_shape, unet_ms=u, swinir_ms=sr, pipeline_ms=pipe, sum_ms=u + sr))
        print(R['runs'][-1], flush=True)
        del m; torch.cuda.empty_cache()
json.dump(R, open(os.path.join(OUT, 'e4_recheck_1120.json'), 'w'), indent=1)
