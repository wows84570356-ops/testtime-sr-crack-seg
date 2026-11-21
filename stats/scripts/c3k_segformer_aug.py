"""c3k_segformer_aug.py — numbers for Supplementary Table S37 (augmentation-trained SegFormer baseline and the HR-trained
SegFormer on degraded inputs).
Pooled IoU of every arm is recomputed from the per-image npz files (e1_segformer_aug: Aug model; e1_segformer_deg: HR-trained SegFormer on
degraded inputs; e1_segformer: HR-trained SegFormer on clean inputs) and asserted against results/revision/e1_segformer_aug/summary.json;
the six comparison quantities are recomputed from the pooled IoUs and asserted against summary.json 'est'; 95% CIs are taken from summary.json
(group bootstrap, 2,000 resamples). Also checks the ranges quoted in Section V-E. Writes out/c3k_segformer_aug.json.
"""
import os
RESULTS_ROOT = os.environ.get('TTSR_RESULTS_ROOT', 'TTSR_RESULTS_ROOT-not-set')
PAPER_SRC = os.environ.get('TTSR_PAPER_SRC', 'TTSR_PAPER_SRC-not-set')
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, '..', 'supplementary')
R = RESULTS_ROOT + r'\results\revision'
SJ = json.load(open(os.path.join(R, 'e1_segformer_aug', 'summary.json')))
DSS = ['OZ', 'YCD', 'ST', 'C5', 'DC', 'QR']
iou = lambda IU: IU[:, 0].sum() / IU[:, 1].sum() * 100
SRC = {**{f'aug_{a}': ('e1_segformer_aug', 'aug', a) for a in ['hr', 'bic2', 'bic3', 'sir2', 'sir3', 'dbic2', 'dbic3']},
       **{f'hrt_{a}': ('e1_segformer_deg', 'hr', a) for a in ['dbic2', 'dbic3', 'dusm2', 'dusm3', 'dsir2', 'dsir3', 'dsit2', 'dsit3']},
       **{f'hrt_{a}': ('e1_segformer', 'hr', a) for a in ['hr', 'bic2', 'usm2', 'sir2', 'bic3', 'usm3', 'sir3']}}
EST = {}
for s in ('2', '3'):
    EST[f'gap_clean_x{s}'] = (f'hrt_sir{s}', f'aug_bic{s}')
    EST[f'gap_deg_x{s}'] = (f'hrt_dsir{s}', f'aug_dbic{s}')
    EST[f'gap_deg_ft_x{s}'] = (f'hrt_dsit{s}', f'aug_dbic{s}')
    EST[f'aug_lr_loss_x{s}'] = (f'aug_bic{s}', 'aug_hr')
    EST[f'sr_on_aug_x{s}'] = (f'aug_sir{s}', f'aug_bic{s}')
EST['aug_hr_cost'] = ('aug_hr', 'hrt_hr')

def main():
    Rj = {'summary': SJ, 'folds': {}, 'checks': {}}
    for ds in DSS:
        pooled = {k: [] for k in SRC}; folds = []
        for f in range(5):
            cache = {}
            v = {}
            for k, (folder, proto, arm) in SRC.items():
                p = f'{R}/{folder}/{ds}_{proto}_f{f}_s0.npz'
                if p not in cache:
                    cache[p] = np.load(p, allow_pickle=True)
                z = cache[p]; A = z['arms'].tolist()
                X = z['rows'][:, A.index(arm), :2]
                pooled[k].append(X); v[k] = float(iou(X))
            stems = [cache[p]['stems'].tolist() for p in cache]
            assert all(st == stems[0] for st in stems), (ds, f)
            folds.append(dict(fold=f, n=len(stems[0]), iou=v, est={k: v[a] - v[b] for k, (a, b) in EST.items()}))
        P = {k: np.concatenate(pooled[k]) for k in SRC}
        assert len(P['aug_hr']) == SJ[ds]['n'], ds
        for k in SRC:
            assert abs(iou(P[k]) - SJ[ds]['iou'][k]) < 1e-6, (ds, k, iou(P[k]), SJ[ds]['iou'][k])
        for k, (a, b) in EST.items():
            assert abs(iou(P[a]) - iou(P[b]) - SJ[ds]['est'][k]) < 1e-6, (ds, k)
        assert set(SJ[ds]['est']) == set(EST), ds
        Rj['folds'][ds] = folds
    E = {ds: SJ[ds]['est'] for ds in DSS}; C = {ds: SJ[ds]['ci95'] for ds in DSS}
    K = Rj['checks']
    deg = [abs(E[d][f'gap_deg_x{s}']) for d in DSS for s in '23']
    K['gap_deg_abs_range_12'] = [min(deg), max(deg)]
    K['gap_deg_all_negative_ci'] = all(C[d][f'gap_deg_x{s}'][1] < 0 for d in DSS for s in '23')
    K['gap_deg_ft_x3_range'] = [min(E[d]['gap_deg_ft_x3'] for d in DSS), max(E[d]['gap_deg_ft_x3'] for d in DSS)]
    K['gap_deg_ft_x3_ci_includes0'] = {d: C[d]['gap_deg_ft_x3'][0] < 0 < C[d]['gap_deg_ft_x3'][1] for d in DSS}
    K['gap_clean_x3'] = {d: round(E[d]['gap_clean_x3'], 3) for d in DSS}
    K['gap_clean_x3_ci_excl0'] = {d: not (C[d]['gap_clean_x3'][0] < 0 < C[d]['gap_clean_x3'][1]) for d in DSS}
    K['sr_on_aug_max'] = max(E[d][f'sr_on_aug_x{s}'] for d in DSS for s in '23')
    K['sr_on_aug_range_x2'] = [min(E[d]['sr_on_aug_x2'] for d in DSS), max(E[d]['sr_on_aug_x2'] for d in DSS)]
    K['sr_on_aug_range_x3'] = [min(E[d]['sr_on_aug_x3'] for d in DSS), max(E[d]['sr_on_aug_x3'] for d in DSS)]
    K['aug_lr_loss_x3'] = {d: round(E[d]['aug_lr_loss_x3'], 3) for d in DSS}
    K['aug_hr_cost'] = {d: round(E[d]['aug_hr_cost'], 3) for d in DSS}
    for k, v in K.items():
        print(f'  {k}: {v}')
    json.dump(Rj, open(os.path.join(OUT, 'c3k_segformer_aug.json'), 'w'), indent=1)
    print('pooled IoUs and estimates of all six datasets match summary.json')

if __name__ == '__main__':
    main()
