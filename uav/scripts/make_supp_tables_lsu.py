"""Supplementary Tables S16-S27 (LSU UAV analysis) as a standalone LaTeX file.

    python scripts/make_supp_tables_lsu.py [--results results] [--out supplementary_lsu.tex]

Inputs (in --results): results_u2.json ... results_u6.json, brush_census_summary.json, gt_band_width_tiles.json.
Run lsu_recompute.py first and pass --results results_recomputed to build the tables from the released CSV counts
(results_u6.json and gt_band_width_tiles.json are then read from ../results).
The tables are numbered S1-S12 in the standalone file; in the merged supplementary material they are S16-S27 in the
same order (S16/S17 per seed x2/x3, S18 bands, S19/S20 matching, S21/S22 coverage, S23 PR, S24/S25 false alarms,
S26 width, S27 annotation band width). The precision-recall figure (Figure S1) is made by make_fig_lsu.py."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument('--results', default=str(ROOT / 'results'))
ap.add_argument('--out', default=str(ROOT / 'supplementary_lsu.tex'))
args = ap.parse_args()
O, OUT = Path(args.results), Path(args.out)


def jl(name):
    p = O / name if (O / name).exists() else ROOT / 'results' / name
    return json.load(open(p, encoding='utf-8'))


u2 = jl('results_u2.json')['U2']
u3 = jl('results_u3.json')
u4 = jl('results_u4.json')
u5 = jl('results_u5.json')
u6 = jl('results_u6.json')
gw = jl('gt_band_width_tiles.json')
bc = jl('brush_census_summary.json')

ALTS = ['15 m', '20 m', '25 m', '30 m', '35 m', '40 m', '45 m', '50 m', '75 m', '100 m']
BANDS = ['15 m', '20–25 m', '30–40 m', '45 m', '≥50 m']
BL = {'15 m': '15 m', '20–25 m': '20--25 m', '30–40 m': '30--40 m', '45 m': '45 m', '≥50 m': '50--100 m'}
AL = lambda a: a.replace(' m', '\\,m')
BLT = lambda b: BL[b].replace(' m', '\\,m')
SR = {'sir': 'SwinIR-S', 'ldm': 'DMNet'}
ARMS7 = ['native', 'bic2', 'sir2', 'ldm2', 'bic3', 'sir3', 'ldm3']
def mc(a, b):
    return '\\makecell{' + a + '\\\\' + b + '}'


ARML = {'native': 'Native', 'bic2': mc('Bic.', '$\\times$2'), 'sir2': mc('SwinIR-S', '$\\times$2'), 'ldm2': mc('DMNet', '$\\times$2'),
        'bic3': mc('Bic.', '$\\times$3'), 'sir3': mc('SwinIR-S', '$\\times$3'), 'ldm3': mc('DMNet', '$\\times$3')}


def s(v, d=2):
    t = f'{v:+.{d}f}'
    return t.replace('-', '$-$') if t[0] == '-' else t


def u(v, d=1):
    t = f'{v:.{d}f}'
    return t.replace('-', '$-$')


def ci(c, d=2):
    return '---' if c is None else f'[{s(c[0], d)}, {s(c[1], d)}]'


def table(cap, label, colspec, header, rows, notes, size='\\footnotesize'):
    L = ['\\begin{table}[H]\\centering', size, '\\begin{threeparttable}', f'\\caption{{{cap}}}\\label{{{label}}}',
         f'\\begin{{tabular}}{{{colspec}}}', '\\toprule', header + ' \\\\', '\\midrule']
    L += rows
    L += ['\\bottomrule', '\\end{tabular}', '\\begin{tablenotes}[flushleft]\\footnotesize', f'\\item[] {notes}',
          '\\end{tablenotes}', '\\end{threeparttable}', '\\end{table}', '']
    return '\n'.join(L)


T = []
for sc in (2, 3):
    rows = []
    for sr in ('sir', 'ldm'):
        for k, a in enumerate(ALTS):
            d = u2[f'{a}|x{sc}|{sr}']
            nch = d['n_chunks']; dag = '$^\\dagger$' if nch == 2 else ''
            cc = 'n.e.' if nch < 2 else ci(d['ci_chunk_dR']) + dag
            rows.append(f"{SR[sr] if k == 0 else ''} & {AL(a)} & {nch} & {u(d['bic_RP'][0])}/{u(d['bic_RP'][1])} & {u(d['sr_RP'][0])}/{u(d['sr_RP'][1])} & "
                        f"{'/'.join(s(x, 1) for x in d['dR_seeds'])} & {s(d['dR_mean'])} $\\pm$ {d['dR_sd']:.2f} & {s(d['dP_mean'])} $\\pm$ {d['dP_sd']:.2f} & "
                        f"{'Yes' if d['rule'] else 'No'} & {cc} & {ci(d['ci_image_dR'])} \\\\")
        if sr == 'sir':
            rows.append('\\midrule')
    T.append(table(f'Per-seed recall and precision differences (SR minus bicubic, $\\times${sc}) at single altitudes',
                   f'tab:s_lsu_seed_x{sc}', '@{}llrlllllll@{\\hspace{6pt}}l@{}',
                   'SR model & Alt. & Runs & ' + mc('Bic.', 'R/P') + ' & ' + mc('SR', 'R/P') + ' & ' + mc('$\\Delta$R', 'seeds 0/1/2') + ' & ' + mc('$\\Delta$R', 'mean $\\pm$ SD') + ' & ' + mc('$\\Delta$P', 'mean $\\pm$ SD') + ' & Rule & ' + mc('$\\Delta$R', 'run CI') + ' & ' + mc('$\\Delta$R', 'image CI'),
                   rows,
                   'R, P: component recall and precision (\\%, mean of three segmenter seeds); $\\Delta$: SR minus bicubic, paired within seed. Rule: $\\Delta$R larger than its seed SD and $\\Delta$P $\\ge -2$ points; it is a screening rule, not a significance test. Run CI: 95\\% percentile interval of 2,000 bootstrap resamples of the consecutive image runs of the official split; image CI: resampling of test images within the altitude, which are correlated within a run and therefore give intervals that are too narrow. Both hold the three seeds fixed. n.e.: not estimable (one run). $^\\dagger$Two runs: the resampling has three outcomes, so the interval is the range of the two run values and is descriptive only.',
                   size='\\scriptsize'))
rows = []
for sc in (2, 3):
    for sr in ('sir', 'ldm'):
        for k, b in enumerate(BANDS):
            d = u2[f'{b}|x{sc}|{sr}']; dag = '$^\\dagger$' if d['n_chunks'] == 2 else ''
            arm = ('$\\times$' + str(sc) + ' ' + SR[sr]) if k == 0 else ''
            rows.append(f"{arm} & {BLT(b)} & {d['n_images']} & {d['n_chunks']} & "
                        f"{s(d['dR_mean'])} $\\pm$ {d['dR_sd']:.2f} & {s(d['dP_mean'])} $\\pm$ {d['dP_sd']:.2f} & {'Yes' if d['rule'] else 'No'} & "
                        f"{ci(d['ci_chunk_dR'])}{dag} & {ci(d['ci_chunk_dP'])}{dag} & {ci(d['ci_image_dR'])} & {ci(d['ci_image_dP'])} \\\\")
        if not (sc == 3 and sr == 'ldm'):
            rows.append('\\midrule')
T.append(table('Recall and precision differences (SR minus bicubic) by altitude band, with run-level and image-level 95\\% intervals',
               'tab:s_lsu_band', '@{}llrrllllllll@{}'.replace('llllllll', 'lllllll'),
               'Arm & Band & ' + mc('Im-', 'ages') + ' & Runs & ' + mc('$\\Delta$R', 'mean $\\pm$ SD') + ' & ' + mc('$\\Delta$P', 'mean $\\pm$ SD') + ' & Rule & ' + mc('$\\Delta$R', 'run CI') + ' & ' + mc('$\\Delta$P', 'run CI') + ' & ' + mc('$\\Delta$R', 'image CI') + ' & ' + mc('$\\Delta$P', 'image CI'),
               rows,
               'The 15\\,m test images were taken with a different camera from the training images and are listed separately from 20--25\\,m. The run-level interval is the primary interval; conclusions rely on the 30--40\\,m (ten runs) and 50--100\\,m (seven runs) bands. $^\\dagger$Two runs: descriptive range only. Other definitions as in Table~\\ref{tab:s_lsu_seed_x2}.',
               size='\\scriptsize'))
CF = list(next(iter(u3.values())).keys())
def cfl(c):
    r, a, o = c.split('|'); return {'any': 'A', 'px10': 'P', 'frac10': 'F'}[r] + a + ('r' if o == '1' else '')
rows = []
for name in ALTS + ['20–25 m', '30–40 m', '≥50 m']:
    for sc in (2, 3):
        for sr in ('sir', 'ldm'):
            r = u3[f'{name}|x{sc}|{sr}']
            lab = AL(name) if name in ALTS else BLT(name)
            rows.append(f"{lab if (sc == 2 and sr == 'sir') else ''} & {SR[sr]}\\,$\\times${sc} & " + ' & '.join('$\\bullet$' if r[c]['rule'] else '$\\cdot$' for c in CF) + ' \\\\')
    if name in ('100 m',):
        rows.append('\\midrule')
T.append(table('Outcome of the operational rule under 17 matching and minimum-area configurations', 'tab:s_lsu_match',
               '@{}ll' + 'c' * len(CF) + '@{}', 'Alt. & Arm & ' + ' & '.join(cfl(c) for c in CF), rows,
               '$\\bullet$: rule met; $\\cdot$: not met. Matching rule: A, any overlap (as in the main text); P, overlap of at least 10 pixels; F, overlap of at least 10\\% of the ground-truth component area (recall) or of the predicted component area (precision). The number is the minimum predicted-component area in pixels, applied to precision; r: the area filter is also applied before recall. The main-text setting is A50. Every change of outcome comes from $\\Delta$P crossing the $-2$-point margin by at most 0.6 points; the sign of $\\Delta$R never changes (Table~\\ref{tab:s_lsu_match_d}).',
               size='\\scriptsize'))
SEL6 = ['any|50|0', 'px10|50|0', 'frac10|50|0', 'any|0|0', 'any|200|0', 'frac10|200|0', 'any|50|1', 'any|200|1']
rows = []
for name in ALTS:
    for sc in (2, 3):
        for sr in ('sir', 'ldm'):
            r = u3[f'{name}|x{sc}|{sr}']
            rows.append(f"{AL(name) if (sc == 2 and sr == 'sir') else ''} & {SR[sr]}\\,$\\times${sc} & " +
                        ' & '.join(f"{s(r[c]['dR'], 1)}/{s(r[c]['dP'], 1)}" for c in SEL6) + ' \\\\')
T.append(table('$\\Delta$R/$\\Delta$P (points, SR minus bicubic, mean of three seeds) under selected matching configurations', 'tab:s_lsu_match_d',
               '@{}ll' + 'l' * len(SEL6) + '@{}', 'Alt. & Arm & ' + ' & '.join(cfl(c) for c in SEL6), rows,
               'Configuration codes as in Table~\\ref{tab:s_lsu_match}; A50 is the main-text setting. Values for all 17 configurations are in the released results file.',
               size='\\scriptsize'))
for tol in (2, 5):
    rows = []
    for name in ALTS + ['20–25 m', '30–40 m', '≥50 m']:
        d = u4[name]
        def dc(k):
            x = d[f'd_{k}_tol{tol}']; return f"{s(x['mean'])} $\\pm$ {x['sd']:.2f}"
        lab = AL(name) if name in ALTS else BLT(name)
        rows.append(f"{lab} & {d['n_skel_px']:,} & {u(d['native'][f'tol{tol}'][0])} & {u(d['bic2'][f'tol{tol}'][0])} & {dc('sir2')} & {dc('ldm2')} & "
                    f"{u(d['bic3'][f'tol{tol}'][0])} & {dc('sir3')} & {dc('ldm3')} & {s(d['d_sir2_tol2']['dR'])} / {s(d['d_sir3_tol2']['dR'])} \\\\")
        if name == '100 m':
            rows.append('\\midrule')
    T.append(table(f'Skeleton coverage within {tol} pixels (\\%) and its difference between SR and bicubic inputs', f'tab:s_lsu_cov{tol}',
                   '@{}lrrrllrlll@{}',
                   'Alt. & ' + mc('Skeleton', 'pixels') + ' & Native & ' + mc('Bic.', '$\\times$2') + ' & ' + mc('$\\Delta$ SwinIR-S', '$\\times$2') + ' & ' + mc('$\\Delta$ DMNet', '$\\times$2') + ' & ' + mc('Bic.', '$\\times$3') + ' & ' + mc('$\\Delta$ SwinIR-S', '$\\times$3') + ' & ' + mc('$\\Delta$ DMNet', '$\\times$3') + ' & ' + mc('$\\Delta$R SwinIR-S', '$\\times$2 / $\\times$3'),
                   rows,
                   f'Coverage: fraction of ground-truth skeleton pixels (centerline of the brush mask) within {tol} native pixels of the predicted mask at threshold 0.5, on the native grid; mean of three seeds. $\\Delta$: SR minus bicubic, mean $\\pm$ seed SD. The last column repeats the component recall differences for comparison.',
                   size='\\scriptsize'))
rows = []
for b in ['15 m', '20–25 m', '30–40 m', '45 m', '≥50 m']:
    d = u5[b]
    for t in range(9):
        rows.append(f"{BLT(b) if t == 0 else ''} & {d['thr'][t]:.1f} & " + ' & '.join(f"{u(d[a]['R'][t])}/{u(d[a]['P'][t])}" for a in ARMS7) + ' \\\\')
    if b != '≥50 m':
        rows.append('\\midrule')
T.append(table('Component recall/precision (\\%) as a function of the binarization threshold', 'tab:s_lsu_pr', '@{}ll' + 'l' * 7 + '@{}',
               'Band & Thr. & ' + ' & '.join(ARML[a] for a in ARMS7), rows,
               'Mean of three seeds. Recall: fraction of ground-truth components touched by the prediction; precision: fraction of predicted components of at least 50 pixels that touch a ground-truth component. The main text uses a threshold of 0.5.',
               size='\\scriptsize'))
rows = []
for name in ALTS + ['20–25 m', '30–40 m', '≥50 m']:
    d = u5[name]; lab = AL(name) if name in ALTS else BLT(name)
    rows.append(f"{lab} & {d['n_images']} & {d['megapixels']:.0f} & " + ' & '.join(f"{d[a]['fa_per_image'][4]:.1f} ({d[a]['fa_per_mpx'][4]:.1f})" for a in ARMS7) +
                ' & ' + '/'.join(str(sum(d[f'dominates_{k}'])) for k in ['sir2', 'ldm2', 'sir3', 'ldm3']) + ' \\\\')
    if name == '100 m':
        rows.append('\\midrule')
T.append(table('False-alarm components per image (per megapixel) at a threshold of 0.5, and number of thresholds at which SR satisfies the comparison with bicubic',
               'tab:s_lsu_fa', '@{}lrr' + 'l' * 7 + 'l@{}', 'Alt. & Images & MP & ' + ' & '.join(ARML[a] for a in ARMS7) + ' & Thr. met', rows,
               'False alarm: predicted component of at least 50 pixels that touches no ground-truth component; counted per 576$\\times$576 region, so a component cut by a region boundary counts once per region, as in the recall and precision. MP: evaluated megapixels. Thr. met: number of the nine thresholds (0.1--0.9) at which SR recall exceeds bicubic recall at the same scale and SR precision is at least bicubic precision minus 2 points (SwinIR-S\\,$\\times$2 / DMNet\\,$\\times$2 / SwinIR-S\\,$\\times$3 / DMNet\\,$\\times$3).',
               size='\\scriptsize'))
rows = []
for b in ['30–40 m', '45 m', '≥50 m']:
    d = u5[b]
    for t in range(9):
        rows.append(f"{BLT(b) if t == 0 else ''} & {d['thr'][t]:.1f} & " + ' & '.join(f"{d[a]['fa_per_image'][t]:.1f}" for a in ARMS7) + ' \\\\')
    if b != '≥50 m':
        rows.append('\\midrule')
T.append(table('False-alarm components per image as a function of the threshold', 'tab:s_lsu_fa_thr', '@{}ll' + 'r' * 7 + '@{}',
               'Band & Thr. & ' + ' & '.join(ARML[a] for a in ARMS7), rows, 'Mean of three seeds; definitions as in Table~\\ref{tab:s_lsu_fa}.',
               size='\\scriptsize'))
rows = []
for name in ALTS + ['20–25 m', '30–40 m', '≥50 m']:
    for sc in (2, 3):
        for sr in ('sir', 'ldm'):
            k = f'{name}|x{sc}|{sr}'
            if k not in u6:
                continue
            d = u6[k]; m = d['median_width_native_bic_sr']; dag = '$^\\dagger$' if d['n_chunks'] == 2 else ''
            lab = AL(name) if name in ALTS else BLT(name) + ' (band)'
            rows.append(f"{lab if (sc == 2 and sr == 'sir') else ''} & {SR[sr]}\\,$\\times${sc} & {d['n_chunks']} & {d['n_points_seed_mean']:,.0f} & "
                        f"{m[0]:.2f} / {m[1]:.2f} / {m[2]:.2f} & {s(d['median_diff_sr_minus_bic'])} & {ci(d['ci_chunk_sr_minus_bic'])}{dag if d['ci_chunk_sr_minus_bic'] else ''} & "
                        f"{s(d['median_diff_bic_minus_native'])} & {ci(d['ci_chunk_bic_minus_native'])}{dag if d['ci_chunk_bic_minus_native'] else ''} & {d['frac_sr_wider']:.2f} / {d['frac_sr_narrower']:.2f} \\\\")
    if name == '100 m':
        rows.append('\\midrule')
T.append(table('Predicted width (native pixels) at the same ground-truth centerline points', 'tab:s_lsu_width', '@{}llrrllllll@{}',
               'Alt. & Arm & Runs & ' + mc('Points', 'per seed') + ' & ' + mc('Median', 'native / bic. / SR') + ' & ' + mc('SR$-$', 'bic.') + ' & Run CI & ' + mc('Bic.$-$', 'native') + ' & Run CI & ' + mc('SR wider /', 'narrower'),
               rows,
               'Points: ground-truth skeleton points at which the native, bicubic, and SR predictions (same scale and seed) all lie within 2 native pixels. Width: $(2d-1)/s$, where $d$ is the maximum distance transform of the full-resolution predicted mask within 2 native pixels of the point and $s$ the scale ($s=1$ for native). Differences are medians of paired differences; run CI as in Table~\\ref{tab:s_lsu_seed_x2} (1,000 resamples). The 45\\,m band equals the 45\\,m altitude and is not repeated. The masks have no width ground truth, so only differences between inputs are reported. $^\\dagger$Two runs: descriptive range only.',
               size='\\scriptsize'))
SRCL = {'Parrot AnafiUSA': 'Photo (Parrot ANAFI USA)', 'DJI FC8482': 'Photo (DJI FC8482)', 'video 3840x2160': 'Video frame (3840$\\times$2160)'}
rows = []
keys = sorted(bc, key=lambda k: (int(k.split('|')[0]), k.split('|')[1]))
for k in keys:
    alt, src = k.split('|'); d = bc[k]
    rows.append(f"{alt}\\,m & {SRCL[src]} & {d['n']} & {d['n_test']} & {d['med']:.1f} & {d['p10']:.1f}--{d['p90']:.1f} & {d['within_iqr']:.1f} & "
                f"{d['med'] * int(alt):,.0f} & {d['gsd'] or '---'} & {d['mm'] or '---'} \\\\")
T.append(table('Brush width of the original UAV masks (all 2,403 images, all splits; no tiling or resizing)', 'tab:s_lsu_brush', '@{}llrrrlrrrr@{}',
               'Alt. & Source & ' + mc('Im-', 'ages') + ' & Test & ' + mc('Median', '(pixels)') + ' & ' + mc('P10--P90', '(pixels)') + ' & ' + mc('Within-image', 'IQR (pixels)') + ' & ' + mc('Width$\\times$alt.', '(pixel$\\cdot$m)') + ' & ' + mc('GSD', '(mm/px)') + ' & ' + mc('Width', '(mm)'),
               rows,
               f"Width: $2d-1$ at skeleton pixels, where $d$ is the distance transform of the mask; per image the median is taken, and the columns summarize these per-image medians over the images of each altitude and source. Within-image IQR: median over images of the interquartile range within an image. GSD $=H\\times36/(f_{{35}}\\times W)$ from the EXIF 35\\,mm-equivalent focal length $f_{{35}}$ and the nominal altitude $H$; video frames have no EXIF data. Test images only: 45--100\\,m 7--11 pixels; the five 35\\,m test runs have medians of 49, 31, 14, 12, and 12 pixels. Training tiles of the segmenter (3--10\\,m, 576$\\times$576): median {gw['train_3-10m'][0]:.1f} pixels (interquartile range {gw['train_3-10m'][1]:.1f}--{gw['train_3-10m'][2]:.1f}).",
               size='\\scriptsize'))

HEAD = r"""\documentclass[11pt]{article}
\usepackage[a4paper,margin=1.6cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amssymb,booktabs,threeparttable,float,multirow,makecell}
\usepackage[hidelinks]{hyperref}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\cellalign}{lt}
\setlength{\tabcolsep}{2.6pt}
\renewcommand{\arraystretch}{1.05}
\title{Supplementary Material: Reanalysis of the LSU UAV evaluation}
\author{}
\date{}
\begin{document}
\maketitle
All tables use the U-Net of the main text, trained on 3--10\,m tiles with three seeds, and the 268 official test images at 15--100\,m (6,104 regions of 576$\times$576 pixels). Upsampled inputs are segmented as $s^2$ sub-tiles, and their probability maps are average-pooled back to the native grid before scoring, as in the main text. Unless stated, the threshold is 0.5, a ground-truth component counts as detected if any predicted pixel overlaps it, and component precision counts predicted components of at least 50 pixels. Recomputing the main-text counts from the stored probability maps reproduced them to within four predicted components (ground-truth counts identical). The official split assigns consecutive runs of 3--20 images to the test set (one to five runs per altitude); these runs are the primary resampling unit.

"""
OUT.write_text(HEAD + '\n'.join(T) + '\n\\end{document}\n', encoding='utf-8')
print('wrote', OUT.name, len(T), 'tables')
