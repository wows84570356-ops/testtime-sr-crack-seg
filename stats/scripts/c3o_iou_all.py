"""c3o_iou_all.py — IoU of every input that the main text quotes without a table: the HR-trained U-Net on clean LR
inputs including Real-ESRGAN, and on the realistic degradation (original and fine-tuned SR weights), with the augmentation-trained
U-Net, five folds pooled, seed 0.  Read from the released per-image files (results/per_image); IoU = sum of intersections / sum of
unions.  Checks every value that Table 4 (tab_gain.tex) prints for the same input to 0.05 points, and the degraded SR-augmentation gap.
Real-ESRGAN on degraded inputs was run on fold 0 only and is given separately.  Writes out/c3o_iou_all.json.  CPU only.
"""
import os
RESULTS_ROOT = os.environ.get('TTSR_RESULTS_ROOT', 'TTSR_RESULTS_ROOT-not-set')
PAPER_SRC = os.environ.get('TTSR_PAPER_SRC', 'TTSR_PAPER_SRC-not-set')
import json, os, re
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CANDS = [os.path.join(HERE, '..', '..', 'results', 'per_image')]
PI = next(p for p in CANDS if os.path.isdir(p))
OUT = os.path.join(HERE, '..', 'supplementary')
DS = ['Ozgenel', 'YCD', 'SteelCrack', 'Crack500', 'DeepCrack', 'QRCD']
iou = lambda g: 100 * g.intersection_px.sum() / g.union_px.sum()
hr = pd.concat([pd.read_csv(os.path.join(PI, 'hr_trained_unet', f'{d}.csv'), low_memory=False) for d in DS])
hr = hr[hr.seed == 0]
sk = pd.read_csv(os.path.join(PI, 'hr_trained_unet_skeleton_eval.csv'), low_memory=False)
sk = sk[(sk.seed == 0) & sk.input.str.contains('realesrgan')]
au = pd.read_csv(os.path.join(PI, 'augmentation_trained_unet.csv'), low_memory=False)
au = au[au.seed == 0] if 'seed' in au else au
R = {}
for d in DS:
    for s in (2, 3):
        c = {}
        for k in ('bicubic', 'unsharp', 'swinir_s', 'dmnet'):
            g = hr[(hr.dataset == d) & (hr.input == f'{k}_x{s}')]; assert g.fold.nunique() == 5; c[k] = iou(g)
        g = sk[(sk.dataset == d) & (sk.input == f'realesrgan_x{s}')]; assert g.fold.nunique() == 5; c['realesrgan'] = iou(g)
        for k in ('bicubic', 'unsharp', 'swinir_s', 'swinir_s_finetuned', 'dmnet', 'dmnet_finetuned'):
            g = hr[(hr.dataset == d) & (hr.input == f'degraded_{k}_x{s}')]; assert g.fold.nunique() == 5; c['deg_' + k] = iou(g)
        g = sk[(sk.dataset == d) & (sk.input == f'degraded_realesrgan_x{s}')]; assert g.fold.nunique() == 1 and g.fold.iloc[0] == 0
        c['deg_realesrgan_fold0'] = iou(g)
        g = hr[(hr.dataset == d) & (hr.input == f'degraded_swinir_s_x{s}') & (hr.fold == 0)]; c['deg_swinir_s_fold0'] = iou(g)
        g = hr[(hr.dataset == d) & (hr.input == f'degraded_bicubic_x{s}') & (hr.fold == 0)]; c['deg_bicubic_fold0'] = iou(g)
        g = hr[(hr.dataset == d) & (hr.input == f'degraded_unsharp_x{s}') & (hr.fold == 0)]; c['deg_unsharp_fold0'] = iou(g)
        for k in ('bicubic', 'deg_bicubic'):
            inp = f'degraded_bicubic_x{s}' if k == 'deg_bicubic' else f'bicubic_x{s}'
            g = au[(au.dataset == d) & (au.input == inp)]; assert g.fold.nunique() == 5; c['aug_' + k] = iou(g)
        for key, frame, inp in (('hr', hr, 'hr'), ('swinir_s_finetuned', hr, f'swinir_s_finetuned_x{s}'), ('dmnet_finetuned', hr, f'dmnet_finetuned_x{s}'),
                                ('aug_hr', au, 'hr'), ('aug_swinir_s', au, f'swinir_s_x{s}')):
            g = frame[(frame.dataset == d) & (frame.input == inp)]; assert g.fold.nunique() == 5, (d, s, key); c[key] = iou(g)
        R[f'{d}.x{s}'] = c
rng = lambda v: (round(min(v), 1), round(max(v), 1))
x3 = [R[f'{d}.x3'] for d in DS]
assert rng([c['aug_hr'] - c['aug_bicubic'] for c in x3]) == (0.3, 3.4), 'V-D 0.3-3.4 (text said 3.5 from rounded values)'
cost = [R[f'{d}.x3']['hr'] - R[f'{d}.x3']['aug_hr'] for d in DS if d != 'DeepCrack']
assert rng(cost) == (0.4, 1.7) and round(R['DeepCrack.x3']['aug_hr'] - R['DeepCrack.x3']['hr'], 1) == 1.9, 'V-D 0.4-1.7 and 1.9'
assert round(max(R[k]['aug_swinir_s'] - R[k]['aug_bicubic'] for k in R), 1) == 0.7, 'V-D at most 0.7'
for s, lo_hi in ((2, (1.2, 11.7)), (3, (1.6, 19.1))):
    assert rng([R[f'{d}.x{s}']['swinir_s'] - R[f'{d}.x{s}']['swinir_s_finetuned'] for d in DS]) == lo_hi, ('V-F fine-tuning cost', s)
assert round(max(R[k]['dmnet'] - R[k]['dmnet_finetuned'] for k in R), 1) == 22.7, 'V-F DMNet 22.7'
print('V-D and V-F ranges reproduced')
T = open(os.path.join(PAPER_SRC, 'tab_gain.tex'), encoding='utf-8').read() if os.path.isfile(os.path.join(PAPER_SRC, 'tab_gain.tex')) else None
if T:
    NM = {'Ozgenel': r'{\"O}zgenel'}
    num = lambda x: float(x.replace(r'\textminus{}', '-'))
    for s in (2, 3):
        blk = T.split(r'\multirow{6}{*}{$\times$' + str(s) + '}')[1].split(r'\midrule')[0].split(r'\bottomrule')[0]
        for d in DS:
            line = [l for l in blk.split('\n') if NM.get(d, d) + ' &' in l][0]
            cells = [x.strip() for x in line.split('&')]
            i0 = [i for i, x in enumerate(cells) if NM.get(d, d) == x][0]
            bic, sr, aug, gdeg = num(cells[i0 + 1]), num(cells[i0 + 2]), num(cells[i0 + 6]), num(cells[i0 + 10].rstrip('\\ '))
            c = R[f'{d}.x{s}']
            assert abs(c['bicubic'] - bic) < 0.051 and abs(c['swinir_s'] - sr) < 0.051 and abs(c['aug_bicubic'] - aug) < 0.051, (d, s, c, bic, sr, aug)
            assert abs((c['deg_swinir_s'] - c['aug_deg_bicubic']) - gdeg) < 0.051, (d, s, c['deg_swinir_s'] - c['aug_deg_bicubic'], gdeg)
    print('Table 4 values reproduced')
json.dump(R, open(os.path.join(OUT, 'c3o_iou_all.json'), 'w'), indent=1)
for k, v in R.items():
    print(k, {a: round(b, 1) for a, b in v.items()})
