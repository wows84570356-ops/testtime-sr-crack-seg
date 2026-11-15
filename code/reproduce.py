"""Recompute numbers of the paper directly from the released CSV files (no model, no images needed).

    python reproduce.py                 # the three check values listed in README.md
    python reproduce.py --all           # every dataset x scale SR-minus-bicubic value of Table 4 and Table S29 seeds

Dataset IoU = sum(intersection_px) / sum(union_px) over all test images of the dataset (threshold 0.5); differences are
paired on the same images.  Only the standard library and numpy are used; the group-bootstrap intervals are produced by
stats.py.
"""
import argparse
import csv
import gzip
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..'))
DATASETS = ['Ozgenel', 'YCD', 'SteelCrack', 'Crack500', 'DeepCrack', 'QRCD']


def rows(path):
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'rt', newline='', encoding='utf-8') as f:
        yield from csv.DictReader(f)


def iou_table(path, dataset=None, training=None, seed=None):
    """-> {(dataset, training, seed, input): (sum I, sum U)}"""
    acc = {}
    for r in rows(path):
        if dataset and r['dataset'] != dataset:
            continue
        if training and r['segmenter_training'] != training:
            continue
        if seed is not None and int(r['seed']) != seed:
            continue
        k = (r['dataset'], r['segmenter_training'], int(r['seed']), r['input'])
        a = acc.setdefault(k, [0.0, 0.0])
        a[0] += float(r['intersection_px'])
        a[1] += float(r['union_px'])
    return {k: v[0] / v[1] * 100 for k, v in acc.items()}


def check_ozgenel_x3():
    t = iou_table(os.path.join(ROOT, 'results', 'per_image', 'hr_trained_unet', 'Ozgenel.csv'), 'Ozgenel', 'hr_trained', 0)
    d = t[('Ozgenel', 'hr_trained', 0, 'swinir_s_x3')] - t[('Ozgenel', 'hr_trained', 0, 'bicubic_x3')]
    print(f'Ozgenel x3, HR-trained U-Net, SwinIR-S minus bicubic: {d:+.2f} IoU points   (paper: +8.3, Table 4)')
    return d


def check_segformer_qrcd():
    t = iou_table(os.path.join(ROOT, 'results', 'per_image', 'revision', 'segformer.csv'), 'QRCD', 'hr_trained', 0)
    d = t[('QRCD', 'hr_trained', 0, 'swinir_s_x3')] - t[('QRCD', 'hr_trained', 0, 'bicubic_x3')]
    print(f'QRCD x3, HR-trained SegFormer, SwinIR-S minus bicubic: {d:+.2f} IoU points   (paper: +4.5, SegFormer table)')
    return d


def check_crackfree():
    n = fa = 0
    for r in rows(os.path.join(ROOT, 'results', 'per_image', 'revision', 'crackfree_all_tiles.csv')):
        if r['dataset'] == 'Ozgenel' and r['input'] == 'realesrgan_x3':
            n += 1
            fa += int(int(r['pred_components_ge10px']) >= 1)
    v = fa / n * 100
    print(f'Ozgenel, all {n} crack-free tiles, Real-ESRGAN x3 false-alarm rate: {v:.1f}%   (paper: 12.9%, Table S36)')
    return v


def all_sr_minus_bicubic():
    for ds in DATASETS:
        t = iou_table(os.path.join(ROOT, 'results', 'per_image', 'hr_trained_unet', f'{ds}.csv'), ds, 'hr_trained', 0)
        print(ds, ' '.join(f"x{s}: {t[(ds, 'hr_trained', 0, f'swinir_s_x{s}')] - t[(ds, 'hr_trained', 0, f'bicubic_x{s}')]:+.2f}" for s in (2, 3)))
    print('U-Net seeds 1 and 2 (x3), SR minus bicubic:')
    t = iou_table(os.path.join(ROOT, 'results', 'per_image', 'revision', 'unet_seeds_1_2.csv'), training='hr_trained')
    for ds in DATASETS:
        print(' ', ds, ' '.join(f"seed {s}: {t[(ds, 'hr_trained', s, 'swinir_s_x3')] - t[(ds, 'hr_trained', s, 'bicubic_x3')]:+.2f}" for s in (1, 2)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--all', action='store_true')
    a = ap.parse_args()
    check_ozgenel_x3()
    check_segformer_qrcd()
    check_crackfree()
    if a.all:
        all_sr_minus_bicubic()
