"""c3p_uav_extra.py — the UAV values that the main text quotes without a table (Section V-H):
(a) bicubically downsampled 3-10 m test tiles: component recall of bicubic, SwinIR-S, and DMNet input at x2 and x3 per seed
    (results_g1_pub_unet.json of the UAV evaluation; only these inputs are read);
(b) native images pooled over 15, 20, and 25 m: component recall and precision of every input, including the SR models fine-tuned on
    the LSU degradation, from the released per-altitude counts (uav/data/maintext_counts_by_altitude.csv; counts summed over the three
    altitudes per seed, then the mean of the three seeds);
(c) native component recall per altitude (mean of three seeds).
Asserts the ranges quoted in V-H.  Writes out/c3p_uav_extra.json.  CPU only.
"""
import os
RESULTS_ROOT = os.environ.get('TTSR_RESULTS_ROOT', 'TTSR_RESULTS_ROOT-not-set')
PAPER_SRC = os.environ.get('TTSR_PAPER_SRC', 'TTSR_PAPER_SRC-not-set')
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, '..', 'supplementary')
G1 = os.path.join(os.environ.get('TTSR_LSU_ROOT', 'TTSR_LSU_ROOT-not-set'), 'unet', 'results_g1_pub_unet.json')
CANDS = [os.path.join(HERE, '..', '..', 'uav', 'data')]
UD = next(p for p in CANDS if os.path.isdir(p))
R = {'synthetic': {}, 'pooled_15_25': {}, 'native_recall': {}}
g = json.load(open(G1, encoding='utf-8'))
seeds = sorted(g)
for s in (2, 3):
    for m in ('bic', 'sir', 'ldm'):
        R['synthetic'][f'{m}{s}'] = [100 * g[k][f'{m}{s}']['comp_recall'] for k in seeds]
for m in ('sir', 'ldm'):
    for s in (2, 3):
        d = np.array(R['synthetic'][f'{m}{s}']) - np.array(R['synthetic'][f'bic{s}'])
        R['synthetic'][f'{m}{s}_minus_bic'] = [float(d.mean()), float(d.std(ddof=1))]
assert [round(x, 1) for x in R['synthetic']['sir2_minus_bic']] == [5.2, 0.7] and [round(x, 1) for x in R['synthetic']['sir3_minus_bic']] == [5.2, 2.1]
d = pd.read_csv(os.path.join(UD, 'maintext_counts_by_altitude.csv'))
p = d[d.altitude_m.isin([15, 20, 25])].groupby(['seed', 'input', 'scale'])[['gt_components', 'gt_detected', 'pred_components', 'pred_true']].sum().reset_index()
p['R'] = 100 * p.gt_detected / p.gt_components; p['P'] = 100 * p.pred_true / p.pred_components
m = p.groupby(['input', 'scale'])[['R', 'P']].mean()
for (inp, sc), r in m.iterrows():
    R['pooled_15_25'][f'{inp}|{sc}'] = [float(r.R), float(r.P)]
nat = m.loc[('native', 1)]
dP2 = [nat.P - m.loc[(i, 2)].P for i in ('bicubic', 'swinir_s', 'dmnet')]; dP3 = [nat.P - m.loc[(i, 3)].P for i in ('bicubic', 'swinir_s', 'dmnet')]
assert (round(min(dP2), 1), round(max(dP2), 1)) == (12.2, 13.4) and (round(min(dP3), 1), round(max(dP3), 1)) == (26.8, 27.3)
a = d[d.input == 'native'].groupby(['altitude_m', 'seed'])[['gt_components', 'gt_detected']].sum().reset_index()
a['R'] = 100 * a.gt_detected / a.gt_components
R['native_recall'] = {int(k): float(v) for k, v in a.groupby('altitude_m').R.mean().items()}
b = d.groupby(['altitude_m', 'input', 'scale', 'seed'])[['pred_components', 'pred_true']].sum().reset_index()
b['P'] = 100 * b.pred_true / b.pred_components
bm = b.groupby(['altitude_m', 'input', 'scale']).P.mean().reset_index()
R['native_precision'] = {int(r.altitude_m): float(r.P) for r in bm[bm.input == 'native'].itertuples()}
hi = bm[bm.altitude_m.isin([50, 75, 100]) & ~bm.input.str.endswith('_ft')]
R['precision_50_100_all_inputs'] = [float(hi.P.min()), float(hi.P.max())]
assert (round(hi.P.min()), round(hi.P.max())) == (9, 18)
json.dump(R, open(os.path.join(OUT, 'c3p_uav_extra.json'), 'w'), indent=1)
print('ok', {k: round(v, 1) for k, v in R['native_recall'].items()})
