"""make_supplementary.py — generates the LaTeX source of the supplementary material (stand-alone) from the JSON files written by the other scripts.
Tables: datasets/groups per fold; SR-bicubic; SR-best non-learned; SR-tuned unsharp; information gain; cost of not
retraining; equivalence sensitivity; fold-0 seeds; width-estimator validation; near-duplicate audit; crack-free sensitivity.
Captions above, notes below (threeparttable).  English only; no model names other than those in the paper.
"""
import os
RESULTS_ROOT = os.environ.get('TTSR_RESULTS_ROOT', 'TTSR_RESULTS_ROOT-not-set')
PAPER_SRC = os.environ.get('TTSR_PAPER_SRC', 'TTSR_PAPER_SRC-not-set')
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, '..', 'supplementary')
PS = PAPER_SRC + r''
R3 = json.load(open(os.path.join(OUT, 'c3_stats.json'), encoding='utf-8'))
RU = json.load(open(os.path.join(OUT, 'c3b_usm_p.json')))
R1 = json.load(open(os.path.join(OUT, 'c1_width_synth.json')))
R2 = json.load(open(os.path.join(OUT, 'c2_audit.json')))
RD = json.load(open(os.path.join(OUT, 'c2_dup_detail.json')))
DSS = ['OZ', 'YCD', 'ST', 'C5', 'DC', 'QR']
DSN = {'OZ': r'{\"O}zgenel', 'YCD': 'YCD', 'ST': 'SteelCrack', 'C5': 'Crack500', 'DC': 'DeepCrack', 'QR': 'QRCD'}
MN = {'sir': 'SwinIR-S', 'ldm': 'DMNet'}
NL = {'bic': 'bicubic', 'lan': 'Lanczos', 'usm': 'unsharp'}
NUM = lambda v: f'{v:+.2f}'.replace('-', r'$-$')
CI = lambda lo, hi: f'[{NUM(lo)}, {NUM(hi)}]'

def P(p):
    if p < 1e-10:
        return r'$<$1e$-$10'
    if p < 1e-3:
        m, e = f'{p:.1e}'.split('e')
        return f'{m}e$-${int(e[1:])}'
    return f'{p:.3f}'

def tab(label, caption, colspec, head, rows, notes, size=r'\footnotesize'):
    L = [r'\begin{table}[H]\centering', size, r'\begin{threeparttable}', rf'\caption{{{caption}}}\label{{{label}}}',
         rf'\begin{{tabular}}{{{colspec}}}', r'\toprule', head + r' \\', r'\midrule']
    L += [r + r' \\' for r in rows]
    L += [r'\bottomrule', r'\end{tabular}']
    if notes:
        L += [r'\begin{tablenotes}[flushleft]\footnotesize', r'\item[] ' + notes, r'\end{tablenotes}']
    L += [r'\end{threeparttable}', r'\end{table}', '']
    return L

RX4 = json.load(open(os.path.join(OUT, 'c3c_x4.json')))
LSU_SRC = os.path.join(PS, 'supplementary_lsu_1113.tex')
LSU_BODY = 'supplementary_lsu_body_1113.tex'

L = [r'\documentclass[11pt]{article}', r'\usepackage[a4paper,margin=1.6cm]{geometry}', r'\usepackage[T1]{fontenc}', r'\usepackage[utf8]{inputenc}',
     r'\usepackage{amsmath,amssymb,booktabs,threeparttable,float,multirow,makecell,graphicx,pdflscape}', r'\usepackage[hidelinks]{hyperref}',
     r'\renewcommand{\thetable}{S\arabic{table}}', r'\renewcommand{\thefigure}{S\arabic{figure}}', r'\renewcommand{\cellalign}{lt}',
     r'\setlength{\tabcolsep}{4pt}', r'\renewcommand{\arraystretch}{1.08}',
     r'\title{Supplementary Material\\[2pt]\large Test-time super-resolution as a scale adapter for crack segmentation: an evaluation on six public datasets and multi-altitude UAV imagery}',
     r'\author{}', r'\date{}', r'\begin{document}', r'\maketitle',
     r'Part~A (Tables~\ref{tab:s_groups}--\ref{tab:s_x4}) concerns the six public datasets; Part~B (Figure~\ref{fig:s_lsu_pr} and Tables~\ref{tab:s_lsu_seed_x2}--\ref{tab:s_lsu_brush}) the reanalysis of the UAV evaluation; '
     r'Tables~\ref{tab:s_ece}--\ref{tab:s_iouall} (Part~A, continued) give the calibration of the segmenter, the variation between training seeds, the spectrum-matching control, '
     r'the comparison at the best threshold and in AP, the full results of the second non-blind SR model, the results of the second segmenter, the crack-width dependence of the SR gain for the three segmenters, the degradation sweep with unseen degradation types, the false-alarm rates on all crack-free tiles, the augmentation-trained SegFormer baseline, the results of the third segmenter, and the IoU of every input of the main protocol; Table~\ref{tab:s_uavextra} (Part~B, continued) gives the UAV values quoted in Section~V-H.', '',
     r'\section*{Part A: Six public datasets}',
     r'All tables use the HR-trained U-Net (ResNet34 encoder), five folds, segmenter seed 0, unless stated. Differences are paired on the same test images. '
     r'Intervals are percentile intervals of a group-level bootstrap (2,000 resamples of source photographs); $p$-values are two-sided normal approximations '
     r'using the bootstrap standard error; the Holm correction is applied within each family of 12 dataset--scale comparisons of one SR model ($\alpha=0.05$). '
     r'Intervals and $p$-values quantify sampling uncertainty over source photographs conditional on the trained models; they do not include training (fold or seed) variability.', '']

rows = []
for ds in DSS:
    g = R3['groups'][ds]; a = R2[ds]
    rows.append(f"{DSN[ds]} & {g['n_images']:,} & {g['n_groups']:,} & {'/'.join(map(str, g['per_fold']))} & {'/'.join(map(str, g['groups_per_fold']))} & {'/'.join(map(str, a['per_fold_crackfree']))}")
L += tab('tab:s_groups', 'Images, source groups (resampling unit), and crack-free tiles per fold', '@{}lrrlll@{}',
         'Dataset & Images & Groups & Images per fold & Groups per fold & Crack-free tiles per fold', rows,
         r'Groups are source photographs ({\"O}zgenel, Crack500, QRCD) or individual images (YCD, SteelCrack, DeepCrack). Crack-free tiles (fewer than 20 crack pixels) exist only in the two tiled datasets; they enter the IoU through false-positive pixels only.')

for fam, cap, lab in (('F1_sr_bic', 'SR minus bicubic upsampling: paired IoU difference, 95\\% interval, $p$, and Holm-corrected $p$', 'tab:s_srbic'),
                      ('F2_sr_best', 'SR minus the best non-learned upsampler (bicubic, Lanczos, or unsharp masking, whichever is highest)', 'tab:s_srbest')):
    rows = []
    for m in ('sir', 'ldm'):
        for i, ds in enumerate(DSS):
            for s in (2, 3):
                e = R3[fam][f'{m}.{ds}.x{s}']
                first = MN[m] if (i == 0 and s == 2) else ''
                extra = f" & {NL[e['best_nonlearned'][:3]]}" if fam == 'F2_sr_best' else ''
                rows.append(f"{first} & {DSN[ds]} & $\\times${s} & {e['n_groups']:,} & {NUM(e['d'])} & {CI(e['lo'], e['hi'])} & {P(e['p'])} & {P(e['p_holm'])}{extra}")
        if m == 'sir':
            rows.append(r'\midrule')
    rows = [r for r in rows]
    head = 'SR model & Dataset & Scale & Groups & Diff. & 95\\% CI & $p$ & Holm $p$' + (' & Best non-learned' if fam == 'F2_sr_best' else '')
    spec = '@{}lllrrlll' + ('l' if fam == 'F2_sr_best' else '') + '@{}'
    body = [r.replace(r'\midrule \\', r'\midrule') for r in [x + (' \\\\' if x != r'\midrule' else '') for x in rows]]
    T = [r'\begin{table}[H]\centering', r'\footnotesize', r'\begin{threeparttable}', rf'\caption{{{cap}}}\label{{{lab}}}', rf'\begin{{tabular}}{{{spec}}}', r'\toprule', head + r' \\', r'\midrule']
    T += body + [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}[flushleft]\footnotesize',
                 r'\item[] IoU points; positive values favor SR. All 24 comparisons remain significant after the Holm correction.', r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}', '']
    L += T

rows = []
for ds in DSS:
    for s in (2, 3):
        r = RU[f'sir.{ds}.x{s}']; a = r['sr_minus_tuned_usm']; b = r['sr_minus_oracle_usm']
        ch = '; '.join(sorted(set(r['choices_per_fold']))).replace('=', '$=$')
        rows.append(f"{DSN[ds]} & $\\times${s} & {ch} & {NUM(a['d'])} & {CI(a['lo'], a['hi'])} & {P(a['p'])} & {P(a['p_holm'])} & {NUM(b['d'])} {CI(b['lo'], b['hi'])}")
L += tab('tab:s_usm', 'SwinIR-S minus the tuned unsharp mask (radius and amount selected on the four training folds of each test fold)', '@{}llp{2.6cm}rlllp{2.6cm}@{}',
         'Dataset & Scale & Settings chosen per fold & Diff. & 95\\% CI & $p$ & Holm $p$ & vs.\\ oracle unsharp',
         rows, size=r'\scriptsize', notes=r'$r$: radius in HR pixels, $p$: amount in \%; the default unsharp mask of the main text has radius $s$ and amount 100\%. Grid searched on the four training folds of each test fold: radius $\in\{0.5,1,2\}\times s$ HR px, amount $\in\{50,100,200,300,500,800\}\%$. The last column compares SR with the unsharp setting that is best on the test images themselves (an upper bound for any tuning rule).')

for fam, cap, lab, note in (('F3_info_gain', 'Information gain: SR-retrained minus bicubic-retrained segmenter (five folds, seed 0)', 'tab:s_gain',
                             r'Equivalence: 90\% interval inside $\pm$2 IoU points (two one-sided tests, $\alpha=0.05$). The 95\% intervals and the normal-approximation $p$ can disagree for skewed bootstrap distributions.'),
                            ('F4_cost', 'Retraining gap (HR-trained segmenter with SR input minus bicubic-retrained segmenter; negative values favor retraining)', 'tab:s_cost',
                             r'Negative values mean that the retrained segmenter is better. Equivalence as in Table~\ref{tab:s_gain}.')):
    body = []
    for m in ('sir', 'ldm'):
        for i, ds in enumerate(DSS):
            for s in (2, 3):
                e = R3[fam][f'{m}.{ds}.x{s}']
                eq = 'yes' if (e['ci90'][0] > -2 and e['ci90'][1] < 2) else 'no'
                first = MN[m] if (i == 0 and s == 2) else ''
                body.append(f"{first} & {DSN[ds]} & $\\times${s} & {NUM(e['d'])} & {CI(*e['ci95'])} & {CI(*e['ci90'])} & {P(e['p'])} & {P(e['p_holm'])} & {eq} \\\\")
        if m == 'sir':
            body.append(r'\midrule')
    T = [r'\begin{table}[H]\centering', r'\footnotesize', r'\begin{threeparttable}', rf'\caption{{{cap}}}\label{{{lab}}}', r'\begin{tabular}{@{}lllrllllc@{}}', r'\toprule',
         r'SR model & Dataset & Scale & Diff. & 95\% CI & 90\% CI & $p$ & Holm $p$ & Equiv.\ $\pm$2 \\', r'\midrule'] + body + \
        [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}[flushleft]\footnotesize', r'\item[] ' + note, r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}', '']
    L += T

rows = []
FN = {'F3_info_gain': 'Information gain', 'F4_cost': 'Retraining gap'}
for fam in ('F3_info_gain', 'F4_cost'):
    for m in ('sir', 'ldm'):
        for s in (2, 3):
            e = R3['equiv'][f'{fam}.{m}.x{s}']
            cells = []
            for mg in ('1.0', '1.5', '2.0', '3.0'):
                ne = e[mg]['not_equiv']
                cells.append(f"{e[mg]['n_equiv']}/6" + (f" ({', '.join(DSN[{v: k for k, v in {'OZ': 'Ozgenel', 'YCD': 'YCD', 'ST': 'SteelCrack', 'C5': 'Crack500', 'DC': 'DeepCrack', 'QR': 'QRCD'}.items()}[x]] for x in ne)})" if ne else ''))
            rows.append(f"{FN[fam]} & {MN[m]} & $\\times${s} & " + ' & '.join(cells))
rows = [r.replace(', ', ',\\newline ') if r.count(',') >= 2 else r for r in rows]
L += tab('tab:s_equiv', 'Sensitivity of the equivalence conclusions to the margin (datasets whose 90\\% interval lies inside $\\pm$margin, out of 6)', '@{}p{2.1cm}p{1.4cm}lp{3.4cm}p{2.6cm}p{2.6cm}p{1.6cm}@{}',
         'Quantity & SR model & Scale & $\\pm$1 & $\\pm$1.5 & $\\pm$2 & $\\pm$3', rows,
         r'Datasets in parentheses are those that are not equivalent at that margin. At $\pm$1 the width of the 90\% intervals of QRCD, YCD, and DeepCrack (1.0--2.1 points) exceeds the margin, so equivalence cannot be shown there irrespective of the point estimate.')

rows = []
S = R3['seeds_fold0']
for ds in DSS:
    for s in (2, 3):
        v = S[f'{ds}.x{s}']
        rows.append(f"{DSN[ds]} & $\\times${s} & {NUM(v[0])} & {NUM(v[1])} & {NUM(v[2])} & {'yes' if (all(x > 0 for x in v) or all(x < 0 for x in v)) else 'no'}")
L += tab('tab:s_seeds', 'SR (SwinIR-S) minus bicubic on fold 0 for three segmenter seeds', '@{}llrrrc@{}', 'Dataset & Scale & Seed 0 & Seed 1 & Seed 2 & Same sign', rows,
         r'IoU points on the test images of fold 0 only; the five-fold results in the main text use seed 0.')

for mode, cap in (('binary', 'binary rasterization (pixel centre inside the line)'), ('aa', 'anti-aliased rasterization (8$\\times$ supersampled coverage, thresholded at 0.5)')):
    rows = []
    for w in range(1, 13):
        vals = [R1[mode][str(w)][str(a)]['bias_mean'] for a in (0, 15, 30, 45, 60, 75, 90)]
        cells = ['--' if np.isnan(v) else NUM(v) for v in vals]
        mx = max(abs(v) for v in vals if not np.isnan(v))
        rows.append(f"{w} & " + ' & '.join(cells) + f" & {mx:.2f}")
    L += tab(f'tab:s_width_{mode}', f'Bias of the width estimator $\\hat w = 2d-1$ on synthetic straight lines, {cap}', '@{}rrrrrrrrr@{}',
             r'True width (px) & 0$^\circ$ & 15$^\circ$ & 30$^\circ$ & 45$^\circ$ & 60$^\circ$ & 75$^\circ$ & 90$^\circ$ & max $|$bias$|$', rows,
             r'Bias $=$ mean estimated width minus true width (HR pixels) over skeleton points more than 15 px from the line ends, averaged over sub-pixel centreline offsets of 0, 0.25, and 0.5 px. Same functions as the evaluation code (skeletonization and Euclidean distance transform). ``--'': the 1-px line disappears for some offsets under anti-aliasing. The bias does not grow with width; because ground-truth and predicted widths use the same estimator, it cancels to first order in the width differences reported in the main text, whereas absolute widths are underestimated by about 0.5--1 px.')

rows = []
for ds in DSS:
    nd = R2[ds]['near_dup']
    rows.append(f"{DSN[ds]} & {nd['cross_fold']['ham10_ncc95']} & {nd['cross_fold']['ham10_ncc90']} & {nd['same_fold_other_group']['ham10_ncc95']} & {nd['cross_fold']['ham10_any']}")
L += tab('tab:s_dup', 'Near-duplicate check of all HR images (perceptual hash, 64 bit; normalised cross-correlation of 32$\\times$32 thumbnails)', '@{}lp{2.4cm}p{2.4cm}p{3.2cm}p{3.2cm}@{}',
         'Dataset & Cross-fold pairs, NCC $\\geq$ 0.95 & Cross-fold pairs, NCC $\\geq$ 0.90 & Same-fold pairs of different groups, NCC $\\geq$ 0.95 & Cross-fold candidate pairs (Hamming $\\leq$ 10)', rows,
         r'Counts are image pairs. Pairs within the same source group are excluded by construction (same fold).')
rows = []
for ds in ('OZ', 'DC', 'ST'):
    for p in RD[ds]['photo_pairs']:
        ga = p['group_a'].replace('_', '\\_'); gb = p['group_b'].replace('_', '\\_')
        rows.append(f"{DSN[ds]} & {ga} & {p['fold_a']} & {gb} & {p['fold_b']}")
oz = RD['OZ']['iou_effect']['values']
L += tab('tab:s_duplist', 'Source images involved in cross-fold near-duplicate pairs', '@{}lllll@{}', 'Dataset & Image A & Fold & Image B & Fold', rows,
         rf"The seven {DSN['OZ']} pairs are the same photographs stored twice under different file names (re-encoded JPEGs; 84 tiles, 2.8\% of the dataset). Removing all 14 photographs changes the SR-minus-bicubic gain on {DSN['OZ']} from {oz['x3.sir3-bic3']['all']:+.2f} to {oz['x3.sir3-bic3']['no_dup_photos']:+.2f} at $\times$3 and from {oz['x2.sir2-bic2']['all']:+.2f} to {oz['x2.sir2-bic2']['no_dup_photos']:+.2f} at $\times$2 (SwinIR-S); the DeepCrack and SteelCrack pairs are similar but not identical images and change the gains by at most 0.02 points.")

rows = []
for ds in ('OZ', 'QR'):
    c = R2[ds]['crackfree_sensitivity']; v = c['values']
    for s in (2, 3):
        for a, nm in ((f'bic{s}', 'bicubic'), (f'sir{s}', 'SwinIR-S'), (f'ldm{s}', 'DMNet'), ('hr', 'HR')):
            e = v[f'x{s}.{a}']
            rows.append(f"{DSN[ds]} & $\\times${s} & {nm} & {e['all']:.2f} & {e['crack_only']:.2f} & {NUM(e['crack_only'] - e['all'])}")
        for a, nm in ((f'sir{s}', 'SwinIR-S'), (f'ldm{s}', 'DMNet')):
            e = v[f'x{s}.{a}-bic{s}']
            rows.append(f"{DSN[ds]} & $\\times${s} & {nm} $-$ bicubic & {e['all']:+.2f} & {e['crack_only']:+.2f} & {NUM(e['crack_only'] - e['all'])}")
L += tab('tab:s_crackfree', 'Effect of the retained crack-free tiles on the IoU of the two tiled datasets', '@{}lllrrr@{}', 'Dataset & Scale & Input & All tiles & Crack tiles only & Change', rows,
         rf"{DSN['OZ']}: 3,007 tiles of which 2,580 contain cracks; QRCD: 544 of which 439. IoU is accumulated over all test images of a dataset, so crack-free tiles contribute only false-positive pixels.")

DB = json.load(open(os.path.join(PS, 'paper_data_unet.json'), encoding='utf-8'))['dose']['bins']
BINS = ['<1', '1-1.5', '1.5-2', '2-3', '3-5', '>5']
rows = []
for ds in DSS:
    for s in (2, 3):
        cells = []
        for b in BINS:
            e = DB[f'unet.{ds}.x{s}.{b}']
            cells.append(f"{e['n']:,}" + (f" ({NUM(e['d'][0])})" if e['d'] else ''))
        rows.append(f"{DSN[ds]} & $\\times${s} & " + ' & '.join(cells))
L += tab('tab:s_bins', 'Number of images per crack-width bin of Figure~2 (median crack width in the LR image) and the SR-minus-bicubic IoU gain of the bin', '@{}llrrrrrr@{}',
         r'Dataset & Scale & $<$1 px & 1--1.5 px & 1.5--2 px & 2--3 px & 3--5 px & $>$5 px', rows,
         r'Each cell gives the number of test images in the bin and, in parentheses, the paired IoU difference SR (SwinIR-S) minus bicubic in IoU points for the HR-trained U-Net (five folds). Bins with fewer than 30 images have no gain and are left empty in Figure~2; the group-bootstrap intervals of the plotted bins are those of Figure~2.')

rows = []
for ds in DSS:
    e = RX4[ds]; v = e['iou']
    c = lambda k: rf"\makecell{{{NUM(e[k]['d'])}\\{{}}{CI(*e[k]['ci95'])}}}"
    rows.append(f"{DSN[ds]} & {e['n_groups']:,} & {v['hr']:.1f} & {v['bic4']:.1f} & {v['usm4']:.1f} & {v['sir4']:.1f} & {c('sir4_bic4')} & {c('sir4_usm4')} & {c('sir3_bic3')} & {c('sir3_usm3')}")
L += tab('tab:s_x4', r'HR-trained U-Net at $\times$4: IoU (\%) per input and paired differences (SwinIR-S minus bicubic, SwinIR-S minus unsharp mask) at $\times$4 and, for comparison, at $\times$3',
         '@{}lrrrrrllll@{}',
         r'Dataset & Groups & HR & \makecell{Bicubic\\$\times$4} & \makecell{Unsharp\\$\times$4} & \makecell{SwinIR-S\\$\times$4} & \makecell{SR $-$ bicubic\\$\times$4} & \makecell{SR $-$ unsharp\\$\times$4} & \makecell{SR $-$ bicubic\\$\times$3} & \makecell{SR $-$ unsharp\\$\times$3}',
         rows, size=r'\scriptsize',
         notes=r'IoU accumulated over the test images of all five folds; the segmenter is the HR-trained U-Net of the main text (seed 0), not retrained. Inputs at $\times$4: bicubic upsampling, unsharp mask with radius 4 HR px and amount 100\%, and SwinIR-S with its official $\times$4 lightweight weights; the $\times$4 LR images were produced by the same bicubic downscaling as the $\times$2 and $\times$3 images. Brackets: 95\% group-bootstrap intervals (2,000 resamples of source photographs), which quantify sampling uncertainty conditional on the trained models and do not include training (fold or seed) variability. All eight $\times$4 differences remain significant after a Holm correction within the six datasets (largest corrected $p$ $=$ ' + P(max(RX4[ds][k]['p_holm6'] for ds in DSS for k in ('sir4_bic4', 'sir4_usm4'))) + r'). Retraining, augmentation, and degradation experiments were not repeated at $\times$4.')

src = open(LSU_SRC, encoding='utf-8').read()
body = src.split(r'\maketitle', 1)[1].split(r'\end{document}', 1)[0].strip('\n')
assert body.count(r'\begin{table}') == 12 and r'\documentclass' not in body
FIG = '\n'.join([r'\begin{figure}[H]\centering', r'\includegraphics[width=\textwidth]{figures/fig_lsu_pr_1113.pdf}',
                 r'\caption{Component precision--recall curves of the HR-trained U-Net on the UAV test images, obtained by varying the binarization threshold from 0.1 to 0.9 (mean of three training seeds), for the native-resolution, bicubic, and SwinIR-S inputs at $\times$2 and $\times$3. '
                 r'(a) 30--40\,m (170 images), (b) 45\,m (30 images), (c) 50--100\,m (50 images). The large open marker on each curve is the threshold of 0.5 used in the main text. '
                 r'Component recall and precision are defined as in Section~IV-F of the main text; the DMNet curves (Table~\ref{tab:s_lsu_pr}) lie within 0.6 points (recall and precision) of the SwinIR-S curves and are omitted for legibility. '
                 r'At 50--100\,m the SR curves lie to the right of the bicubic curve at the same scale over the whole threshold range; at 30--40\,m SR raises recall but lowers precision at every threshold.}',
                 r'\label{fig:s_lsu_pr}', r'\end{figure}', ''])
k = body.index(r'\begin{table}[H]', body.index('tab:s_lsu_pr') - 400)
assert body[k:].lstrip().startswith(r'\begin{table}') and 'tab:s_lsu_pr}' in body[k:k + 600]
body = body[:k] + FIG + body[k:]

def deabbrev_lsu(b):
    """Expand the abbreviations in the headers, row labels, and notes of the UAV tables (extracted body only).
    SR/HR/LR/IoU/UAV and model names are kept."""
    import re as _r
    R = [
     (r'\makecell{Bic.\\R/P}', r'\makecell{Bicubic\\recall / precision}'), (r'\makecell{SR\\R/P}', r'\makecell{SR\\recall / precision}'),
     (r'\makecell{$\Delta$R\\seeds 0/1/2}', r'\makecell{Recall change\\seeds 0/1/2}'),
     (r'\makecell{$\Delta$R\\mean $\pm$ SD}', r'\makecell{Recall change\\mean $\pm$ standard deviation}'),
     (r'\makecell{$\Delta$P\\mean $\pm$ SD}', r'\makecell{Precision change\\mean $\pm$ standard deviation}'),
     (r'\makecell{$\Delta$R\\run CI}', r'\makecell{Recall change\\run confidence interval}'), (r'\makecell{$\Delta$P\\run CI}', r'\makecell{Precision change\\run confidence interval}'),
     (r'\makecell{$\Delta$R\\image CI}', r'\makecell{Recall change\\image confidence interval}'), (r'\makecell{$\Delta$P\\image CI}', r'\makecell{Precision change\\image confidence interval}'),
     (r'\makecell{Bic.\\$\times$2}', r'\makecell{Bicubic\\$\times$2}'), (r'\makecell{Bic.\\$\times$3}', r'\makecell{Bicubic\\$\times$3}'),
     (r'\makecell{$\Delta$ SwinIR-S\\$\times$2}', r'\makecell{SwinIR-S $-$ bicubic\\$\times$2}'), (r'\makecell{$\Delta$ SwinIR-S\\$\times$3}', r'\makecell{SwinIR-S $-$ bicubic\\$\times$3}'),
     (r'\makecell{$\Delta$ DMNet\\$\times$2}', r'\makecell{DMNet $-$ bicubic\\$\times$2}'), (r'\makecell{$\Delta$ DMNet\\$\times$3}', r'\makecell{DMNet $-$ bicubic\\$\times$3}'),
     (r'\makecell{$\Delta$R SwinIR-S\\$\times$2 / $\times$3}', r'\makecell{Recall change, SwinIR-S\\$\times$2 / $\times$3}'),
     (r'\makecell{Bic.$-$\\native}', r'\makecell{Bicubic $-$\\native}'), (r'\makecell{SR$-$\\bic.}', r'\makecell{SR $-$\\bicubic}'),
     (r'\makecell{Median\\native / bic. / SR}', r'\makecell{Median\\native / bicubic / SR}'),
     (r'& Run CI &', r'& \makecell{Run confidence\\interval} &'),
     (r'\makecell{GSD\\(mm/px)}', r'\makecell{Ground sampling\\distance (mm per pixel)}'), (r'\makecell{Width$\times$alt.\\(pixel$\cdot$m)}', r'\makecell{Width $\times$ altitude\\(pixel$\cdot$m)}'),
     (r'\makecell{P10--P90\\(pixels)}', r'\makecell{10th--90th\\percentile (pixels)}'), (r'\makecell{Within-image\\IQR (pixels)}', r'\makecell{Within-image inter-\\quartile range (pixels)}'),
     (r'\makecell{Im-\\ages}', 'Images'),
     (r'Alt. & Arm & A0 & A25 & A50 & A100 & A200 & P0 & P25 & P50 & P100 & P200 & F0 & F25 & F50 & F100 & F200 & A50r & A200r \\',
      r'& & \multicolumn{5}{c}{Any overlap} & \multicolumn{5}{c}{Overlap $\geq$ 10 pixels} & \multicolumn{5}{c}{Overlap $\geq$ 10\% of the component} & \multicolumn{2}{c}{\makecell{Any overlap, area\\filter also for recall}} \\' + '\n'
      + r'\cmidrule(lr){3-7}\cmidrule(lr){8-12}\cmidrule(lr){13-17}\cmidrule(l){18-19}' + '\n'
      + r'Altitude & Arm & 0 & 25 & 50 & 100 & 200 & 0 & 25 & 50 & 100 & 200 & 0 & 25 & 50 & 100 & 200 & 50 & 200 \\'),
     ('Matching rule: A, any overlap (as in the main text); P, overlap of at least 10 pixels; F, overlap of at least 10\\% of the ground-truth component area (recall) or of the predicted component area (precision). The number is the minimum predicted-component area in pixels, applied to precision; r: the area filter is also applied before recall. The main-text setting is A50.',
      'Matching rule (column groups): any overlap (as in the main text); overlap of at least 10 pixels; overlap of at least 10\\% of the ground-truth component area (recall) or of the predicted component area (precision). The column label is the minimum predicted-component area in pixels, applied to precision; in the last two columns the area filter is also applied before recall. The main-text setting is any overlap with a minimum area of 50 pixels.'),
     (r'Alt. & Arm & A50 & P50 & F50 & A0 & A200 & F200 & A50r & A200r \\',
      r'Altitude & Arm & \makecell{Any overlap,\\50 pixels} & \makecell{Overlap $\geq$ 10\\pixels, 50 pixels} & \makecell{Overlap $\geq$ 10\%,\\50 pixels} & \makecell{Any overlap,\\0 pixels} & \makecell{Any overlap,\\200 pixels} & \makecell{Overlap $\geq$ 10\%,\\200 pixels} & \makecell{Any overlap, 50 pixels,\\filter also for recall} & \makecell{Any overlap, 200 pixels,\\filter also for recall} \\'),
     ('A50 is the main-text setting', 'any overlap with a minimum area of 50 pixels is the main-text setting'),
     ('R, P: component recall and precision (\\%, mean of three segmenter seeds); $\\Delta$: SR minus bicubic, paired within seed. Rule: $\\Delta$R larger than its seed SD and $\\Delta$P $\\ge -2$ points;',
      'Recall, precision: component recall and precision (\\%, mean of three segmenter seeds); change: SR minus bicubic, paired within seed. Rule: recall change larger than its seed standard deviation and precision change $\\ge -2$ points;'),
     ('Run CI: 95\\% percentile interval of 2,000 bootstrap resamples', 'Run confidence interval: 95\\% percentile interval of 2,000 bootstrap resamples'),
     ('image CI: resampling of test images within the altitude', 'image confidence interval: resampling of test images within the altitude'),
     ('n.e.: not estimable (one run).', 'Not estimable: one run only.'),
     ('Every change of outcome comes from $\\Delta$P crossing the $-2$-point margin by at most 0.6 points; the sign of $\\Delta$R never changes',
      'Every change of outcome comes from the precision change crossing the $-2$-point margin by at most 0.6 points; the sign of the recall change never changes'),
     (r'\caption{$\Delta$R/$\Delta$P (points, SR minus bicubic, mean of three seeds) under selected matching configurations}', r'\caption{Recall and precision changes (points, SR minus bicubic, mean of three seeds) under selected matching configurations}'),
     ('$\\Delta$: SR minus bicubic, mean $\\pm$ seed SD.', 'Change: SR minus bicubic, mean $\\pm$ seed standard deviation.'),
     ('run CI as in Table', 'run confidence interval as in Table'),
    ]
    for a, bb in R:
        assert b.count(a) >= 1, ('LSU de-abbreviation: not found', a[:70])
        b = b.replace(a, bb)
    b = b.replace('n.e.', 'not estimable')
    b = _r.sub(r'(?<![A-Za-z])Alt\.(?![A-Za-z])', 'Altitude', b)
    b = _r.sub(r'\bCIs\b', 'confidence intervals', b); b = _r.sub(r'\bCI\b', 'confidence interval', b)
    b = _r.sub(r'\bSD\b', 'standard deviation', b); b = _r.sub(r'\bpx\b', 'pixels', b)
    b = b.replace('Bic.', 'Bicubic').replace(' bic.', ' bicubic')
    b = _r.sub(r'\bGSD\b', 'ground sampling distance', b).replace('(ground sampling distance)', '').replace('ground sampling distance: ground sampling distance', 'Ground sampling distance: ground sampling distance')
    b = _r.sub(r'\bIQR\b', 'interquartile range', b)
    b = b.replace('. ground sampling distance $=', '. Ground sampling distance $=')
    for w in ('Recall change', 'Precision change'):
        b = b.replace(rf'\makecell{{{w}\\mean $\pm$ standard deviation}}', rf'\makecell{{{w}\\mean $\pm$ standard\\deviation}}')
        b = b.replace(rf'\makecell{{{w}\\run confidence interval}}', rf'\makecell{{{w}\\run confidence\\interval}}')
        b = b.replace(rf'\makecell{{{w}\\image confidence interval}}', rf'\makecell{{{w}\\image confidence\\interval}}')
    b = b.replace(r'\makecell{Run confidence\\interval}', r'\makecell{Run\\confidence\\interval}')
    for cap in ('Per-seed recall and precision differences (SR minus bicubic, $\\times$2)', 'Per-seed recall and precision differences (SR minus bicubic, $\\times$3)',
                'Recall and precision differences (SR minus bicubic) by altitude band', 'Recall and precision changes (points, SR minus bicubic, mean of three seeds) under selected',
                'Skeleton coverage within 2 pixels', 'Skeleton coverage within 5 pixels', 'Brush width of the original UAV masks'):
        j = b.index(cap); i = b.rindex(r'\begin{table}', 0, j); k = b.index(r'\end{table}', j) + len(r'\end{table}')
        b = b[:i] + '\\begin{landscape}\n' + b[i:k] + '\n\\end{landscape}' + b[k:]
    cap = 'Predicted width (native pixels) at the same ground-truth centerline points'
    j = b.index(cap); i = b.rindex(r'\begin{table}', 0, j); k = b.index(r'\end{table}', j) + len(r'\end{table}')
    blk = b[i:k].replace('& not estimable ', r'& \makecell{not\\estimable} ').replace(r'\begin{tabular}', r'\setlength{\tabcolsep}{2pt}\begin{tabular}', 1)
    b = b[:i] + blk + b[k:]
    left = sorted(set(_r.findall(r'(?:Bic\.|bic\.|\bCIs?\b|\bSD\b|\bpx\b|Alt\.|\bR/P\b|\\Delta\$?R|\\Delta\$?P|\bGSD\b|\bIQR\b|n\.e\.|\bA50\b)', b)))
    print('LSU part, abbreviations left after the pass:', left)
    return b

body = deabbrev_lsu(body)
body = body.replace('Arm & Band &', 'Setting & Band &').replace('Altitude & Arm &', 'Altitude & Setting &')
body = __import__('re').sub(r', so (?=[a-z])', ', and therefore ', body)
for _a, _b in [
    ('Outcome of the operational rule under 17 matching', 'Outcome of the screening rule under 17 matching'),
    ('Recomputing the main-text counts from the stored probability maps reproduced them to within four predicted components (ground-truth counts identical). ', ''),
    ('Two runs: the resampling has three outcomes, and therefore the interval is the range of the two run values and is descriptive only.',
     'Two runs only: a bootstrap over two runs has just three possible outcomes, and therefore the interval shown is the range of the two run values and is descriptive only.'),
    (r'\caption{Component precision--recall curves of the HR-trained U-Net on the UAV test images,',
     r'\caption{Component precision--recall curves of the U-Net trained on native 3--10\,m images, on the UAV test images,'),
    ('\\begin{figure}[H]\\centering\n\\includegraphics[width=\\textwidth]{figures/fig_lsu_pr_1113.pdf}',
     '\\begin{landscape}\n\\begin{figure}[H]\\centering\n\\includegraphics[width=\\linewidth]{figures/fig_lsu_pr_1113.pdf}'),
    ('\\label{fig:s_lsu_pr}\n\\end{figure}', '\\label{fig:s_lsu_pr}\n\\end{figure}\n\\end{landscape}'),
    (r'Every change of outcome comes from the precision change crossing the $-2$-point margin by at most 0.6 points; the sign of the recall change never changes (Table~\ref{tab:s_lsu_match_d}).',
     r'At 40, 75, and 100\,m every change of outcome comes from the precision change crossing the $-2$-point margin; at 25\,m and in the 20--25\,m band at $\times$3 it comes from the recall condition when the minimum area is also applied to recall. Across all 17 configurations (released results file), the recall change switches sign only where it is within 1 point of zero (20\,m at $\times$2 and the 20--25\,m band at $\times$3; selected configurations in Table~\ref{tab:s_lsu_match_d}).'),
]:
    assert body.count(_a) >= 1, ('text replacement not found', _a[:60])
    body = body.replace(_a, _b)
import re as _r2
_LSUD = os.path.join(os.environ.get('TTSR_LSU_ROOT', 'TTSR_LSU_ROOT-not-set'), 'unet', 'revision')
_z = np.load(os.path.join(_LSUD, 'stats.npz'))
_REG = [str(r) for r in _z['regions']]; _PC = _z['P'].astype(np.int64)
assert len(_REG) == 6104 and _PC.shape == (6104, 7, 3, 9, 4) and np.allclose(_z['thr'], np.arange(1, 10) / 10)
_IMG = [_r2.match(r'(.+?__\d+)_\d+_\d+$', r).group(1) for r in _REG]
_ALT = np.array([int(_r2.match(r'UAV_(\d+)m', r).group(1)) for r in _REG])
_ARMS7 = ['native', 'bic2', 'sir2', 'ldm2', 'bic3', 'sir3', 'ldm3']
_U5 = json.load(open(os.path.join(_LSUD, 'results_u5.json'), encoding='utf-8'))
_ALTS = [15, 20, 25, 30, 35, 40, 45, 50, 75, 100]
_U5C = {}

def _u5x(label):
    m = _r2.match(r'(\d+)(?:--(\d+))?\\,m', label.strip()); assert m, label
    lo = int(m.group(1)); hi = int(m.group(2) or lo); alts = [a for a in _ALTS if lo <= a <= hi]
    key = tuple(alts)
    if key in _U5C:
        return _U5C[key]
    sel = np.isin(_ALT, alts); C = _PC[sel].sum(0)
    R = 100 * C[..., 1] / np.maximum(C[..., 0], 1); Pp = 100 * C[..., 3] / np.maximum(C[..., 2], 1); fa = C[..., 2] - C[..., 3]
    nimg = len({_IMG[i] for i in np.where(sel)[0]}); mpx = sel.sum() * 576 * 576 / 1e6
    out = {a: dict(R=R[i].mean(0), P=Pp[i].mean(0), fpi=fa[i].mean(0) / nimg, fpm=fa[i].mean(0) / mpx) for i, a in enumerate(_ARMS7)}
    name = {(20, 25): '20–25 m', (30, 35, 40): '30–40 m', (50, 75, 100): '≥50 m'}.get(key, f'{lo} m')
    for a in _ARMS7:
        ref = _U5[name][a]
        for k, kk, dd in (('R', 'R', 2), ('P', 'P', 2), ('fpi', 'fa_per_image', 2), ('fpm', 'fa_per_mpx', 3)):
            assert np.abs(np.round(out[a][k], dd) - np.array(ref[kk])).max() < 1e-9, ('stats.npz does not reproduce results_u5.json', name, a, k)
    _U5C[key] = out
    return out

def _retab(b, cap, fn):
    j = b.index(cap); i = b.rindex(r'\begin{table}', 0, j); k = b.index(r'\end{table}', j)
    blk = b[i:k]; m0 = blk.index(r'\midrule'); m1 = blk.index(r'\bottomrule')
    out, cur, n, chg = [], None, 0, []
    for ln in blk[m0:m1].split('\n'):
        if not ln.rstrip().endswith('\\\\'):
            out.append(ln); continue
        c = ln.rstrip()[:-2].rstrip().split(' & ')
        if c[0].strip():
            cur = c[0].strip()
        new = fn(cur, c)
        assert len(new) == len(c)
        for x, y in zip(c, new):
            if x != y:
                n += 1; chg.append(f'{cur} {c[1]}: {x} -> {y}')
        out.append(' & '.join(new) + ' \\\\')
    return b[:i] + blk[:m0] + '\n'.join(out) + blk[m1:] + b[k:], n, chg

_f1 = lambda v: f'{v:.1f}'
def _s23(lab, c):
    t = int(round(float(c[1]) * 10)) - 1; d = _u5x(lab)
    return c[:2] + [f"{_f1(d[a]['R'][t])}/{_f1(d[a]['P'][t])}" for a in _ARMS7]
def _s25(lab, c):
    t = int(round(float(c[1]) * 10)) - 1; d = _u5x(lab)
    return c[:2] + [_f1(d[a]['fpi'][t]) for a in _ARMS7]
def _s24(lab, c):
    d = _u5x(lab)
    return c[:3] + [f"{_f1(d[a]['fpi'][4])} ({_f1(d[a]['fpm'][4])})" for a in _ARMS7] + c[10:]
for _cap, _fn in (('Component recall/precision (\\%) as a function of the binarization threshold', _s23),
                  ('False-alarm components per image (per megapixel) at a threshold of 0.5', _s24),
                  ('False-alarm components per image as a function of the threshold', _s25)):
    body, _n, _chg = _retab(body, _cap, _fn)
    print('11-21s re-rounded cells in', _cap[:45], ':', _n, '|', '; '.join(_chg))
for _a, _b, _c in [
    ('Band & Thr. &', 'Band & Threshold &', 2),
    ('& Images & MP &', '& Images & Megapixels &', 1),
    ('& Thr. met \\\\', '& \\makecell{Thresholds\\\\met} \\\\', 1),
    ('MP: evaluated megapixels. Thr. met: number of the nine thresholds', 'Megapixels: evaluated image area. Thresholds met: number of the nine thresholds', 1),
    ('and therefore only differences between inputs are reported. $^\\dagger$Two runs: descriptive range only.',
     'and therefore only differences between inputs are reported. SR wider / narrower: share of the points (three seeds pooled) at which the SR width is larger / smaller than the bicubic width; at the remaining points the two widths are equal. $^\\dagger$Two runs: descriptive range only.', 1),
]:
    assert body.count(_a) == _c, ('11-21s UAV fix', _a[:60], body.count(_a))
    body = body.replace(_a, _b)
_n = body.count('---'); assert _n > 0
body = body.replace('---', '--')
print('11-21s UAV part: empty-cell dashes "---" -> "--":', _n)
body, _n = _r2.subn(r'\$-\$0\.0(0?)(?![0-9])', r'+0.0\1', body)
print('11-21s UAV part: negative zeros ->', _n)
for _a, _b, _c in [('& 1095 &', '& 1,095 &', 1), ('\\begin{tabular}{@{}lrrllllllll@{}}', '\\begin{tabular}{@{}lrcllllllll@{}}', 1)]:
    assert body.count(_a) == _c, ('11-21s2 UAV fix', _a)
    body = body.replace(_a, _b)
import supp_text_style as _semi
body = _semi.fix_lsu(body)
_a = r'\multicolumn{5}{c}{Overlap $\geq$ 10\% of the component}'
assert body.count(_a) == 1, ('S19 header', body.count(_a))
body = body.replace(_a, r'\multicolumn{5}{c}{Overlap $\geq$ 10\%}')
open(os.path.join(PS, LSU_BODY), 'w', encoding='utf-8').write('% Generated by make_supplementary.py from ' + os.path.basename(LSU_SRC) + '; do not edit.\n' + body + '\n')
L += [r'\clearpage', r'\section*{Part B: Reanalysis of the UAV evaluation (LSU dataset)}',
      r'\begingroup\setlength{\tabcolsep}{2.6pt}\renewcommand{\arraystretch}{1.05}', rf'\input{{{LSU_BODY}}}', r'\endgroup', '']

E5 = open(os.path.join(os.path.dirname(PS), 'reports', 'calibration_tables.md'), encoding='utf-8').read()
def md_tables(txt):
    out, cur = [], []
    for ln in txt.splitlines():
        if ln.startswith('|'):
            cells = [c.strip() for c in ln.strip().strip('|').split('|')]
            if not all(set(c) <= set('-: ') for c in cells):
                cur.append(cells)
        elif cur:
            out.append(cur); cur = []
    if cur:
        out.append(cur)
    return out
T1, T2 = [t for t in md_tables(E5) if t[0][0] in ('Dataset', 'Input')]
assert T1[0] == ['Dataset', 'HR', 'bic ×2', 'unsharp ×2', 'SR ×2', 'bic ×3', 'unsharp ×3', 'SR ×3'] and len(T1) == 7, T1[0]
assert T2[0] == ['Input', 'Mean probability', 'Positive rate', 'Pixel share'] and len(T2) == 8, T2[0]
E5N = {'Özgenel': DSN['OZ'], 'YCD': 'YCD', 'SteelCrack': 'SteelCrack', 'Crack500': 'Crack500', 'DeepCrack': 'DeepCrack', 'QRCD': 'QRCD',
       'HR': 'HR', 'bic ×2': r'Bicubic $\times$2', 'bic ×3': r'Bicubic $\times$3', 'unsharp ×2': r'Unsharp $\times$2', 'unsharp ×3': r'Unsharp $\times$3',
       'SR ×2': r'SwinIR-S $\times$2', 'SR ×3': r'SwinIR-S $\times$3'}
ece_rows = [E5N[r[0]] + ' & ' + ' & '.join(r[1:]) + r' \\' for r in T1[1:]]
hc_rows = [E5N[r[0]] + ' & ' + ' & '.join(c.replace('%', r'\%') for c in r[1:]) + r' \\' for r in T2[1:]]
L += [r'\clearpage', r'\section*{Part A (continued): calibration of the HR-trained segmenter}',
      r'\begin{table}[H]\centering', r'\footnotesize', r'\begin{threeparttable}',
      r'\caption{Calibration of the output probabilities of the HR-trained U-Net under each input: (a) expected calibration error (ECE, \%) per dataset and scale; (b) mean predicted probability, observed crack fraction, and share of pixels in the high-confidence bins (predicted probability $\geq 0.47$), six datasets pooled}\label{tab:s_ece}',
      r'\begin{tabular}{@{}lrrrrrrr@{}}', r'\multicolumn{8}{@{}l@{}}{(a) ECE (\%)} \\', r'\toprule',
      r'Dataset & HR & Bicubic $\times$2 & Unsharp $\times$2 & SwinIR-S $\times$2 & Bicubic $\times$3 & Unsharp $\times$3 & SwinIR-S $\times$3 \\', r'\midrule'] + ece_rows + \
     [r'\bottomrule', r'\end{tabular}', r'\par\medskip',
      r'\begin{tabular}{@{}lrrr@{}}', r'\multicolumn{4}{@{}l@{}}{(b) High-confidence bins (predicted probability $\geq 0.47$), six datasets pooled} \\', r'\toprule', r'Input & Mean predicted probability & Observed crack fraction & Share of all pixels \\', r'\midrule'] + hc_rows + \
     [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}[flushleft]\footnotesize',
      r'\item[] HR-trained U-Net (seed 0), five folds pooled; per-pixel probability $=$ sigmoid of the mean logit of the two test-time-augmentation passes. '
      r'ECE with 15 equal-width probability bins over all pixels: $\sum_b |n^{+}_b - \sum_{i\in b} p_i| / N$, where $n^{+}_b$ is the number of crack pixels in bin $b$ and $N$ the total number of pixels. '
      r'Point estimates only; no test is applied. Because most pixels are background with probabilities close to zero, the all-pixel ECE is insensitive to the calibration of the crack pixels; '
      r'panel (b) therefore reports the bins above 0.47 separately. Unsharp: default unsharp mask (radius $s$ HR px, amount 100\%).',
      r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}', '']

FULL = RESULTS_ROOT + r'\results\revision'
E2J = json.load(open(os.path.join(FULL, 'e2', 'summary_e2a.json')))
E2B = json.load(open(os.path.join(OUT, 'c3d_e2_seeds.json')))
FP = json.load(open(os.path.join(FULL, 'e8', 'fp_scan.json')))
QN = {'sr_minus_bic': r'SR $-$ bicubic', 'info_gain': 'Information gain', 'cost_not_retrain': 'Retraining gap'}
AFF = {'hr': ('sr_minus_bic', 'cost_not_retrain'), 'bic3': ('info_gain', 'cost_not_retrain'), 'sir3': ('info_gain',)}
DAG = r'$^{\dagger}$'
for ds in E2B:
    for ver in E2B[ds]:
        for s in E2B[ds][ver]:
            for q in QN:
                assert abs(E2B[ds][ver][s][q]['d'] - E2J[ds][ver]['per_seed'][s][q]) < 1e-6, (ds, ver, s, q)

def seed_cell(e, flag):
    return rf"\makecell{{{NUM(e['d'])}{DAG if flag else ''}\\{{}}{CI(*e['ci95'])}\\{{}}{CI(*e['ci90'])}}}"

BLOCKS = [('OZ', 'main', DSN['OZ'] + ', all tiles'), ('OZ', 'excl_crackfree', DSN['OZ'] + ', crack-free tiles excluded'), ('YCD', 'main', 'YCD'), ('ST', 'main', 'SteelCrack'),
          ('C5', 'main', 'Crack500'), ('DC', 'main', 'DeepCrack'), ('QR', 'main', 'QRCD, all tiles'), ('QR', 'excl_crackfree', 'QRCD, crack-free tiles excluded')]
a_rows, within, outside = {}, {q: [0, 0] for q in QN}, {q: [] for q in QN}
for bi, (ds, ver, name) in enumerate(BLOCKS):
    page = 1 if bi < 4 else 2
    for qi, q in enumerate(QN):
        cells = []
        for s in ('0', '1', '2'):
            e = E2B[ds][ver][s][q]
            fl = ver == 'main' and any(q in AFF[p] for f in E2J[ds][ver]['per_seed'][s]['folds'] for p in f['flag'])
            cells.append(seed_cell(e, fl))
            if ver == 'main':
                ok = e['ci90'][0] > -2 and e['ci90'][1] < 2
                within[q][1] += 1; within[q][0] += int(ok)
                if not ok:
                    outside[q].append((ds, s, e['d'], e['ci90']))
        ag = E2J[ds][ver]['agg'][q]
        a_rows.setdefault(page, []).append((name if qi == 0 else '') + ' & ' + QN[q] + ' & ' + ' & '.join(cells) + rf" & {NUM(ag['mean'])} $\pm$ {ag['sd']:.2f} \\" + (r'\addlinespace[3pt]' if qi == 2 and bi not in (3, 7) else ''))
json.dump(dict(within=within, outside=outside), open(os.path.join(OUT, 's29_within_pm2.json'), 'w'), indent=1)
NG = {ds: E2B[ds]['main']['0']['n_groups'] for ds in E2B}
PRK = [('hr_bic3', r'HR-trained, bicubic $\times$3'), ('hr_sir3', r'HR-trained, SwinIR-S $\times$3'), ('ret_bic3', r'Bicubic-retrained $\times$3'), ('ret_sir3', r'SR-retrained $\times$3')]
MP = {'hr_bic3': 'hr', 'hr_sir3': 'hr', 'ret_bic3': 'bic3', 'ret_sir3': 'sir3'}
b_rows = []
for ds in DSS:
    name = DSN[ds]
    for s in ('0', '1', '2'):
        ps = E2J[ds]['main']['per_seed'][s]; flags = {p for f in ps['folds'] for p in f['flag']}
        b_rows.append((name if s == '0' else '') + f' & {s} & ' + ' & '.join(f"{ps['prec'][k]:.1f} / {ps['rec'][k]:.1f}" + (DAG if MP[k] in flags else '') for k, _ in PRK) + r' \\')
grp = lambda r: 'segformer' if r['model'] == 'segformer' else ('s0' if r['seed'] == 0 else 's12')
G = {k: [r for r in FP if grp(r) == k] for k in ('s0', 's12', 'segformer')}
assert {(r['ds'], r['proto']) for r in G['s0']} == {(d, p) for d in ('OZ', 'QR') for p in ('hr', 'bic2', 'bic3', 'sir2', 'sir3', 'ldm2', 'ldm3', 'aug')} and len(G['s0']) == 80
assert {(r['ds'], r['proto'], r['fold'], r['seed']) for r in G['s12']} == \
    {(d, p, f, s) for d in ('OZ', 'QR') for p in ('hr', 'bic3', 'sir3') for f in range(5) for s in (1, 2)} and len(G['s12']) == 60, 'update the s12 description'
assert {(r['ds'], r['proto'], r['fold']) for r in G['segformer']} == {(d, p, f) for d in ('OZ', 'QR') for p in ('hr', 'bic3', 'sir3') for f in range(5)}, 'update the SegFormer description'
GN = {'s0': r'U-Net, seed 0 (main experiment): HR-trained; bicubic-, SwinIR-S-, and DMNet-retrained at $\times$2 and $\times$3; augmentation baseline; five folds',
      's12': r'U-Net, seeds 1 and 2: HR-trained, bicubic- and SR-retrained at $\times$3; {\"O}zgenel and QRCD, five folds',
      'segformer': r'SegFormer, seed 0: HR-trained, bicubic- and SR-retrained at $\times$3; {\"O}zgenel and QRCD, five folds'}
c_rows = []
for k in ('s0', 's12', 'segformer'):
    v = np.array([r['fp_crackfree_share'] for r in G[k]]) * 100
    c_rows.append(rf"{GN[k]} & {len(v)} & {np.median(v):.2f} & {v.max():.1f} & {int((v > 50).sum())} & {int((v > 20).sum())} \\")
FPX = json.load(open(os.path.join(OUT, 'c3m_fpscan_extra.json')))
for k, name in (('deeplabv3plus', r'DeepLabV3+, seed 0: HR-trained, bicubic- and SR-retrained at $\times$3; {\"O}zgenel and QRCD, five folds'),
                ('segformer_aug', r'SegFormer, seed 0: augmentation-trained; {\"O}zgenel and QRCD, five folds')):
    v = np.array([r['fp_crackfree_share'] for r in FPX if r['model'] == k]) * 100
    assert len(v) == (30 if k == 'deeplabv3plus' else 10) and (v <= 20).all()
    c_rows.append(rf"{name} & {len(v)} & {np.median(v):.2f} & {v.max():.1f} & {int((v > 50).sum())} & {int((v > 20).sum())} \\")
PN = {'hr': 'HR-trained', 'bic2': r'bicubic-retrained $\times$2', 'bic3': r'bicubic-retrained $\times$3', 'sir2': r'SwinIR-S-retrained $\times$2', 'sir3': r'SwinIR-S-retrained $\times$3',
      'ldm2': r'DMNet-retrained $\times$2', 'ldm3': r'DMNet-retrained $\times$3', 'aug': 'augmentation baseline'}
hi = sorted([r for r in FP if r['fp_crackfree_share'] > 0.2], key=lambda r: -r['fp_crackfree_share'])
assert all(r['model'] == 'unet' and r['ds'] == 'OZ' for r in hi)
d_rows = [f"{DSN[r['ds']]}, {PN[r['proto']]}, fold {r['fold']}, seed {r['seed']}" + (DAG if r['fp_crackfree_share'] > 0.5 else '') +
          f" & {r['fp_crackfree_share'] * 100:.1f} & {r['crackfree_tiles_fp_gt1000']} / {r['n_crackfree']} & {r['iou']:.1f} \\\\" for r in hi]
NOTES_A = (r'\item[] (a) SR $-$ bicubic: HR-trained segmenter with SwinIR-S $\times$3 input minus the same segmenter with bicubic $\times$3 input; information gain: SR-retrained minus bicubic-retrained segmenter; '
           r'retraining gap: HR-trained segmenter with SR input minus bicubic-retrained segmenter (negative values favor retraining) (Section~IV-B). Seed 0 is the seed of the main text. '
           rf'Intervals: group bootstrap (2,000 resamples of source photographs; {", ".join(f"{NG[d]:,}" for d in DSS[:-1])}, and {NG[DSS[-1]]:,} groups for the six datasets in the order of the table), percentile; they quantify sampling uncertainty for one trained segmenter per seed. '
           r'The SD over the three seeds quantifies the variation between training runs; the two are reported side by side and not combined. '
           rf'The 90\% interval lies within $\pm$2 points in {within["info_gain"][0]} of {within["info_gain"][1]} dataset--seed combinations for the information gain and in {within["cost_not_retrain"][0]} of {within["cost_not_retrain"][1]} for the retraining gap (all tiles). '
           r'Only {\"O}zgenel and QRCD contain crack-free tiles; the other four datasets have no excluded-tile rows. '
           + DAG + r' Value includes one of the two models flagged in panel (c); the flagged models were not retrained and not removed, and the rows with crack-free tiles excluded use the same models.')
L += [r'\clearpage', r'\section*{Part A (continued): variation between training seeds}',
      r'\begin{table}[H]\centering', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}', r'\begin{threeparttable}',
      r'\caption{Variation between training seeds at $\times$3 on the six datasets (U-Net, three seeds, five folds pooled): '
      r'(a) the three comparisons of Section~V-D per seed, with 95\% and 90\% group-bootstrap intervals, and their mean $\pm$ SD over the seeds ({\"O}zgenel, YCD, SteelCrack on this page; Crack500, DeepCrack, QRCD on the next); '
      r'(b) precision and recall of the four segmenter--input combinations per seed; (c) model-level scan of false positives on crack-free tiles}\label{tab:s_multiseed}',
      r'\begin{tabular}{@{}llllll@{}}', r'\multicolumn{6}{@{}l@{}}{(a) IoU difference (points); each seed cell gives the value and its 95\% and 90\% confidence intervals} \\', r'\toprule',
      r'Dataset & Comparison & Seed 0 & Seed 1 & Seed 2 & Mean $\pm$ SD \\', r'\midrule'] + a_rows[1] + \
     [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}[flushleft]\footnotesize', NOTES_A, r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}', '',
      r'\begin{table}[H]\centering', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}', r'\begin{threeparttable}', r'\addtocounter{table}{-1}',
      r'\caption{(continued) (a) Crack500, DeepCrack, and QRCD}',
      r'\begin{tabular}{@{}llllll@{}}', r'\multicolumn{6}{@{}l@{}}{(a, continued) IoU difference (points); each seed cell gives the value and its 95\% and 90\% confidence intervals} \\', r'\toprule',
      r'Dataset & Comparison & Seed 0 & Seed 1 & Seed 2 & Mean $\pm$ SD \\', r'\midrule'] + a_rows[2] + \
     [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}[flushleft]\footnotesize', r'\item[] Notes as on the first page of this table.', r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}', '',
      r'\begin{table}[H]\centering', r'\footnotesize', r'\begin{threeparttable}', r'\addtocounter{table}{-1}',
      r'\caption{(continued) (b) precision and recall of the four segmenter--input combinations per seed; (c) model-level scan of false positives on crack-free tiles}',
      r'\begin{tabular}{@{}llllll@{}}', r'\multicolumn{6}{@{}l@{}}{(b) Precision / recall (\%), five folds pooled, all tiles} \\', r'\toprule',
      'Dataset & Seed & ' + ' & '.join(n for _, n in PRK) + r' \\', r'\midrule'] + b_rows + \
     [r'\bottomrule', r'\end{tabular}', r'\par\medskip',
      r'\begin{tabular}{@{}p{9.2cm}rrrrr@{}}', r'\multicolumn{6}{@{}l@{}}{(c) Share of false-positive pixels that lie on crack-free tiles (\%), per model under its own input} \\', r'\toprule',
      r'Model group & Models & Median & Max. & $>$50\% & $>$20\% \\', r'\midrule'] + c_rows + \
     [r'\bottomrule', r'\end{tabular}', r'\par\smallskip',
      r'\begin{tabular}{@{}lrrr@{}}', r'\toprule', r'Models above 20\% & Share (\%) & Crack-free tiles with $>$1,000 false-positive pixels & IoU \\', r'\midrule'] + d_rows + \
     [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}[flushleft]\footnotesize',
      r'\item[] (b) Precision $=$ sum of true positives / sum of predicted pixels, recall $=$ sum of true positives / sum of ground-truth pixels, over the five test folds; ' + DAG + r' value of a model flagged in panel (c). '
      r'(c) Flag rule (fixed before the scan): false-positive pixels on crack-free tiles as a share of all false-positive pixels of the model, evaluated with the input of the model itself (HR-trained: HR; retrained: the upsampled input of its protocol; augmentation baseline: bicubic $\times$3), above 50\%. '
      r'Only {\"O}zgenel and QRCD retain crack-free tiles (15\% of the tiles). The scan covers every model of these two datasets evaluated so far; no model was retrained or excluded because of the scan. '
      r'SegFormer models are those of the second-segmenter experiment.',
      r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}', '']

E7T = [t for t in md_tables(open(os.path.join(os.path.dirname(PS), 'reports', 'spectrum_matching_tables.md'), encoding='utf-8').read()) if t[0][0] == 'Dataset'][0]
assert E7T[0][:4] == ['Dataset', 'Scale', 'bic', 'SR'] and len(E7T) == 13, E7T[0]
E7ARM = {2: ['bic2', 'sir2', 'b2s2', 's2b2'], 3: ['bic3', 'sir3', 'b2s3', 's2b3']}
E7 = {}
for ds in DSS:
    acc = None
    for f in range(5):
        z = np.load(os.path.join(FULL, 'e7', f'{ds}_hr_f{f}_s0.npz'), allow_pickle=True)
        al = z['arms'].tolist()
        cur = dict(iu=z['iu05'], tp=z['tp'], pp=z['pp'], gg=z['gg'], conf=z['conf'])
        acc = cur if acc is None else {k: acc[k] + cur[k] for k in acc}
        assert al == E7ARM[2] + E7ARM[3]
    for sc in (2, 3):
        e = {}
        for a in E7ARM[sc]:
            k = al.index(a)
            iou_thr = acc['tp'][k] / (acc['pp'][k] + acc['gg'][k] - acc['tp'][k]) * 100
            e[a] = dict(iou=acc['iu'][k, 0] / acc['iu'][k, 1] * 100, best=float(iou_thr.max()),
                        ece=float(np.abs(acc['conf'][k, :, 2] - acc['conf'][k, :, 1]).sum() / acc['conf'][k, :, 0].sum() * 100))
        b, s, bs, sb = (e[a]['iou'] for a in E7ARM[sc])
        e['gain'] = s - b; e['reached'] = (bs - b) / (s - b) * 100; e['kept'] = (sb - b) / (s - b) * 100
        E7[(ds, sc)] = e
E7DS = {'Özgenel': 'OZ', 'YCD': 'YCD', 'SteelCrack': 'ST', 'Crack500': 'C5', 'DeepCrack': 'DC', 'QRCD': 'QR'}
for r in E7T[1:]:
    ds, sc = E7DS[r[0]], int(r[1].replace('×', '')); e = E7[(ds, sc)]; A = E7ARM[sc]
    for a, v in zip(A, r[2:6]):
        assert abs(e[a]['iou'] - float(v)) < 0.051, (ds, sc, a, e[a]['iou'], v)
    assert abs(e['gain'] - float(r[6])) < 0.051 and abs(e['reached'] - float(r[7].replace('%', '').replace('−', '-'))) < 0.51 and abs(e['kept'] - float(r[8].replace('%', '').replace('−', '-'))) < 0.51, (ds, sc, r[6:9])
    for a, v in zip(A, r[9].split('/')):
        assert abs(e[a]['best'] - float(v)) < 0.051, (ds, sc, a, e[a]['best'], v)
    for a, v in zip(A, r[10].split('/')):
        assert abs(e[a]['ece'] - float(v)) < 0.0051, (ds, sc, a, e[a]['ece'], v)
PCT = lambda v: f'{v:+.0f}'.replace('-', r'$-$').lstrip('+')
s30a, s30b = [], []
for ds in DSS:
    for sc in (2, 3):
        e = E7[(ds, sc)]; A = E7ARM[sc]
        s30a.append((DSN[ds] if sc == 2 else '') + rf' & $\times${sc} & ' + ' & '.join(f"{e[a]['iou']:.1f}" for a in A) + rf" & {NUM(e['gain'])} & {PCT(e['reached'])} & {PCT(e['kept'])} \\")
        s30b.append((DSN[ds] if sc == 2 else '') + rf' & $\times${sc} & ' + ' & '.join(f"{e[a]['best']:.1f}" for a in A) + ' & ' + ' & '.join(f"{e[a]['ece']:.2f}" for a in A) + r' \\')
HD4 = [r'Bicubic', r'SR', r'\makecell{Bicubic with\\SR amplitude}', r'\makecell{SR with\\bicubic amplitude}']
L += [r'\clearpage', r'\section*{Part A (continued): spectrum-matching control}',
      r'\begin{table}[H]\centering', r'\footnotesize', r'\begin{threeparttable}',
      r'\caption{Spectrum-matching control for the HR-trained U-Net: IoU with bicubic input, SR input, bicubic input whose radial amplitude spectrum was matched to the SR output, and SR output whose radial amplitude spectrum was matched back to bicubic. '
      r'(a) IoU at threshold 0.5, SR gain, and the share of the gain reached by amplitude matching or kept after amplitude removal; (b) IoU at the best threshold and ECE for the same four inputs}\label{tab:s_spectrum}',
      r'\begin{tabular}{@{}llrrrrrrr@{}}', r'\multicolumn{9}{@{}l@{}}{(a) IoU (\%) at threshold 0.5; SR gain and shares in points and \%} \\', r'\toprule',
      r'Dataset & Scale & ' + ' & '.join(HD4) + r' & \makecell{SR gain\\(SR $-$ bicubic)} & \makecell{Share\\reached} & \makecell{Share\\kept} \\', r'\midrule'] + s30a + \
     [r'\bottomrule', r'\end{tabular}', r'\par\medskip',
      r'\begin{tabular}{@{}llrrrrrrrr@{}}', r'\multicolumn{10}{@{}l@{}}{(b) IoU (\%) at the best threshold of each dataset and input (0.05--0.95 in steps of 0.05), and ECE (\%)} \\', r'\toprule',
      r' & & \multicolumn{4}{c}{IoU at best threshold} & \multicolumn{4}{c}{ECE} \\', r'\cmidrule(lr){3-6}\cmidrule(l){7-10}',
      r'Dataset & Scale & ' + ' & '.join(HD4) + ' & ' + ' & '.join(HD4) + r' \\', r'\midrule'] + s30b + \
     [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}[flushleft]\footnotesize',
      r'\item[] HR-trained U-Net (seed 0), five test folds pooled, SR $=$ SwinIR-S; no test is applied. '
      r'Matching: for each image and each RGB channel, the 2D Fourier amplitude was divided into 48 radial bands of equal width (frequency normalized to the maximum), and the mean amplitude of each band was scaled to that of the paired image (bicubic to SR, or SR to bicubic); the phase was left unchanged and the DC component was not scaled. '
      r'The result was clipped to [0, 255] and rounded to 8 bits; after this step the match is not exact (one {\"O}zgenel image checked: within 6\% in the middle bands and about 18\% in the highest band). '
      r'Share reached $=$ (IoU of bicubic with SR amplitude $-$ IoU of bicubic) / (IoU of SR $-$ IoU of bicubic); share kept $=$ (IoU of SR with bicubic amplitude $-$ IoU of bicubic) / (IoU of SR $-$ IoU of bicubic). '
      r'The two shares are not complementary and do not sum to 100\%. The control changes only the global radial amplitude; local changes of amplitude and phase at crack edges are not separated. '
      r'ECE: 15 equal-width bins over all pixels, as in Table~\ref{tab:s_ece}.',
      r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}', '']

RT = json.load(open(os.path.join(OUT, 'c3e_thr_dmnet.json'), encoding='utf-8'))
NUMZ = lambda v: '+0.00' if abs(v) < 0.005 else NUM(v)
DCI = lambda e: f"{NUMZ(e['d'])} {CI(e['lo'], e['hi'])}"
DCI2 = lambda e: rf"\makecell[r]{{{NUMZ(e['d'])}\\{{}}{CI(e['lo'], e['hi'])}}}"
s31 = []
for mo in ('sir', 'ldm'):
    for i, ds in enumerate(DSS):
        for s in (2, 3):
            r = RT['s31'][f'{mo}.{ds}.x{s}']
            first = MN[mo] if (i == 0 and s == 2) else ''
            _e1 = R3['F1_sr_bic'][f'{mo}.{ds}.x{s}']; assert abs(_e1['d'] - r['iou05']['d']) < 1e-3, (mo, ds, s)
            s31.append(f"{first} & {DSN[ds]} & $\\times${s} & {DCI(_e1)} & {DCI(r['iou_best'])} & {DCI(r['ap'])} & "
                       f"{r['thr_best']['bic']:.2f} & {r['thr_best']['sr']:.2f} & {NUMZ(r['iou_best']['d'] - r['iou05']['d'])} \\\\")
    if mo == 'sir':
        s31.append(r'\midrule')
pos = all(RT['s31'][k][met]['lo'] > 0 for k in RT['s31'] for met in ('iou05', 'iou_best', 'ap'))
L += [r'\clearpage', r'\section*{Part A (continued): threshold-independent metrics and the second non-blind SR model}',
      r'\begin{table}[H]\centering', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}', r'\begin{threeparttable}',
      r'\caption{SR minus bicubic upsampling at the fixed threshold of 0.5, at the best global threshold of each setting, and in pixel average precision (AP), '
      r'with 95\% group-bootstrap intervals (HR-trained U-Net, five folds pooled, seed 0)}\label{tab:s_threshold}',
      r'\begin{tabular}{@{}llllllrrr@{}}', r'\toprule',
      r' & & & \multicolumn{3}{c}{SR $-$ bicubic [95\% CI]} & \multicolumn{2}{c}{Best threshold} & \\', r'\cmidrule(lr){4-6}\cmidrule(lr){7-8}',
      r'SR model & Dataset & Scale & IoU at 0.5 & IoU at best threshold & AP & Bicubic & SR & \makecell{Gain at best\\$-$ gain at 0.5} \\', r'\midrule'] + s31 + \
     [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}[flushleft]\footnotesize',
      r'\item[] IoU points and AP points; positive values favor SR. IoU at 0.5: the fixed operating point of the main text, pixels accumulated over all test images of a dataset. '
      r'Best threshold: the probability threshold, on a grid of 64 equal steps, that maximizes the pooled IoU of that dataset and input; it is selected on the test images themselves and is an upper bound for the fixed threshold, not a deployable setting. '
      r'AP: area under the pixel precision--recall curve of the pooled test images over the same 64 thresholds. Intervals: percentile intervals of a group bootstrap (2,000 resamples of source photographs); differences were computed before rounding. '
      r'Last column: the SR gain at the best threshold minus the gain at 0.5; negative values indicate that part of the fixed-threshold gain is a shift of the operating point rather than a change of the ranking of pixels. '
      + (r'All 72 CIs exclude zero. ' if pos else r'Not all CIs exclude zero. ') +
      r'The same comparison for SwinIR-S appears as a sentence in Section~V-A of the main text.',
      r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}', '']

s32a, s32b = [], []
AK = ['hr', 'bic', 'lan', 'usm', 'tuned', 'sir', 'ldm']
mx = dict(iou=0.0, skr=0.0, skp=0.0, mae=0.0, bias=0.0, valid=0.0); mxk = {}
for ds in DSS:
    for s in (2, 3):
        r = RT['s32'][f'{ds}.x{s}']; a = r['abs']; w = r['width']; d = r['diff']
        assert abs(R3['F1_sr_bic'][f'ldm.{ds}.x{s}']['d'] - d['ldm_minus_bic']['d']) < 1e-3, (ds, s)
        s32a.append((DSN[ds] if s == 2 else '') + rf' & $\times${s} & ' + ' & '.join(f'{a[k]:.1f}' for k in AK)
                    + f" & {DCI2(R3['F1_sr_bic'][f'ldm.{ds}.x{s}'])} & {DCI2(d['ldm_minus_tuned'])} & {DCI2(d['ldm_minus_sir'])} \\\\")
        SG = lambda v: f'{v:+.2f}'.replace('-', r'$-$').replace('+', r'$+$')
        s32b.append((DSN[ds] if s == 2 else '') + rf' & $\times${s} & ' + ' & '.join(
            (f"{w['sir'][q]:{fmt}} & {w['ldm'][q]:{fmt}}" if q != 'bias' else f"{SG(w['sir'][q])} & {SG(w['ldm'][q])}")
            for q, fmt in (('skr', '.1f'), ('skp', '.1f'), ('mae', '.2f'), ('bias', ''), ('valid', '.1f'))) + r' \\')
        for q, v in (('iou', d['ldm_minus_sir']['d']),) + tuple((q, w['ldm'][q] - w['sir'][q]) for q in ('skr', 'skp', 'mae', 'bias', 'valid')):
            if abs(v) > mx[q]:
                mx[q] = abs(v); mxk[q] = (ds, s)
DSX = lambda q: f"{DSN[mxk[q][0]]} at $\\times${mxk[q][1]}"
L += [r'\begin{table}[H]\centering', r'\scriptsize', r'\setlength{\tabcolsep}{2.6pt}', r'\begin{threeparttable}',
      r'\caption{Full results of the second non-blind SR model, DMNet, next to SwinIR-S (HR-trained U-Net, five folds pooled, seed 0): '
      r'(a) IoU of every input and the paired differences of DMNet against bicubic, the tuned unsharp mask, and SwinIR-S; '
      r'(b) skeleton recall and precision, location-matched width error, and share of ground-truth skeleton points with a valid width, for SwinIR-S and DMNet}\label{tab:s_dmnet}',
      r'\begin{tabular}{@{}llrrrrrrrlll@{}}', r'\multicolumn{12}{@{}l@{}}{(a) IoU (\%) at threshold 0.5 and paired differences (IoU points) with 95\% group-bootstrap intervals} \\', r'\toprule',
      r' & & \multicolumn{7}{c}{IoU of the HR-trained U-Net by input} & \multicolumn{3}{c}{DMNet minus} \\', r'\cmidrule(lr){3-9}\cmidrule(l){10-12}',
      r'Dataset & Scale & HR & Bicubic & Lanczos & Unsharp & \makecell{Tuned\\unsharp} & SwinIR-S & DMNet & Bicubic & Tuned unsharp & SwinIR-S \\', r'\midrule'] + s32a + \
     [r'\bottomrule', r'\end{tabular}', r'\par\medskip',
      r'\begin{tabular}{@{}llrrrrrrrrrr@{}}', r'\multicolumn{12}{@{}l@{}}{(b) Skeleton recall and precision (\%), width MAE and bias (HR pixels), and share of valid widths (\%)} \\', r'\toprule',
      r' & & \multicolumn{2}{c}{Skeleton recall} & \multicolumn{2}{c}{Skeleton precision} & \multicolumn{2}{c}{Width MAE} & \multicolumn{2}{c}{Width bias} & \multicolumn{2}{c}{Valid width} \\',
      r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(l){11-12}',
      r'Dataset & Scale & SwinIR-S & DMNet & SwinIR-S & DMNet & SwinIR-S & DMNet & SwinIR-S & DMNet & SwinIR-S & DMNet \\', r'\midrule'] + s32b + \
     [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}[flushleft]\footnotesize',
      r'\item[] (a) HR: the HR image (reference); Unsharp: bicubic followed by unsharp masking with radius $s$ and amount 100\%; Tuned unsharp: radius and amount selected on the four training folds of each test fold (settings per fold in Table~\ref{tab:s_usm}). '
      r'The SwinIR-S columns and the bicubic, HR, and SwinIR-S rows of the width metrics are the values of the main text; the DMNet values were not reported there except as differences (Tables~\ref{tab:s_srbic}, \ref{tab:s_srbest}, \ref{tab:s_gain}, \ref{tab:s_cost}). '
      r'Intervals: group bootstrap, 2,000 resamples of source photographs; differences were computed before rounding. '
      r'(b) Skeleton recall: share of ground-truth skeleton points with a predicted skeleton pixel within 2 HR pixels; skeleton precision: the converse. Width errors are computed at the matched points only (valid width), as in the main text. '
      rf"Over the 12 dataset--scale combinations, DMNet differed from SwinIR-S by at most {mx['iou']:.2f} IoU points ({DSX('iou')}), {mx['skr']:.2f} points in skeleton recall ({DSX('skr')}), {mx['skp']:.2f} points in skeleton precision ({DSX('skp')}), "
      rf"{mx['mae']:.3f} pixels in width MAE ({DSX('mae')}), {mx['bias']:.3f} pixels in width bias ({DSX('bias')}), and {mx['valid']:.2f} points in the share of valid widths ({DSX('valid')}).",
      r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}', '']
json.dump(dict(max_abs_diff_ldm_vs_sir=mx, where=mxk), open(os.path.join(OUT, 's32_maxdiff.json'), 'w'), indent=1)

SG = json.load(open(os.path.join(OUT, 'c3f_segformer.json'), encoding='utf-8'))
SJ, SF, SQ, SSEL = SG['summary'], SG['folds'], SG['equiv_pm2'], SG['select']
CMPN = [('sr_bic2', r'SR $-$ bicubic ($\times$2)'), ('sr_bic3', r'SR $-$ bicubic ($\times$3)'), ('sr_usm3', r'SR $-$ unsharp ($\times$3)'),
        ('info_gain', r'Information gain ($\times$3)'), ('cost', r'Retraining gap ($\times$3)')]
ARM9 = ['hr', 'bic2', 'usm2', 'sir2', 'bic3', 'usm3', 'sir3', 'ret_bic3', 'ret_sir3']
s33a, s33b, s33c = [], [], []
for ds in DSS:
    S = SJ[ds]
    s33a.append(rf"{DSN[ds]} & {S['n']:,} / {S['groups']:,} & " + ' & '.join(f"{S['iou'][a]:.1f}" for a in ARM9) + r' \\')
    for i, (k, name) in enumerate(CMPN):
        s33b.append((DSN[ds] if i == 0 else '') + f" & {name} & {NUMZ(S['est'][k])} & {CI(*S['ci95'][k])} & {CI(*S['ci90'][k])} & {'yes' if SQ[ds][k] else 'no'} \\\\")
    for r in SF[ds]:
        v, c = r['iou'], r['cmp']
        s33c.append((DSN[ds] if r['fold'] == 0 else '') + f" & {r['fold']} & {r['n']:,} & " + ' & '.join(f'{v[a]:.1f}' for a in ARM9) + ' & '
                    + ' & '.join(NUMZ(c[k]) for k, _ in CMPN) + r' \\')
    if ds != DSS[-1]:
        s33c.append(r'\addlinespace[2pt]')
nwithin = {k: sum(SQ[ds][k] for ds in DSS) for k, _ in CMPN}
selrows = sorted(SSEL['results'].items(), key=lambda kv: (kv[1]['iters'], kv[1]['peak_lr']))
def LRF(v):
    m_, e_ = f'{v:.1e}'.split('e'); m_ = m_.rstrip('0').rstrip('.')
    return rf'${m_}\times10^{{{int(e_)}}}$'
seltxt = '; '.join(f"{v['iters']:,} iterations at peak learning rate {LRF(v['peak_lr'])}: {v['val_hr_iou']:.1f}\\%" for _, v in selrows)
chosen = SSEL['results'][SSEL['chosen']]
HA = [r'HR', r'\makecell{Bic.\\$\times$2}', r'\makecell{Unsh.\\$\times$2}', r'\makecell{SR\\$\times$2}', r'\makecell{Bic.\\$\times$3}', r'\makecell{Unsh.\\$\times$3}', r'\makecell{SR\\$\times$3}',
      r'\makecell{Bic.-\\retr.\\$\times$3}', r'\makecell{SR-\\retr.\\$\times$3}']
L += [r'\clearpage', r'\section*{Part A (continued): second segmenter (SegFormer)}',
      r'\begin{table}[H]\centering', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}', r'\renewcommand{\arraystretch}{0.9}', r'\begin{threeparttable}',
      r'\caption{Second segmenter, SegFormer with a MiT-B2 encoder, on the six public datasets (five folds pooled, one seed; SR $=$ SwinIR-S): '
      r'(a) IoU (\%) of the HR-trained segmenter for each input and of the two retrained segmenters at $\times$3; '
      r'(b) the five paired comparisons with 95\% and 90\% group-bootstrap intervals and the $\pm$2-point equivalence verdict; (c) values per fold}\label{tab:s_segformer}',
      r'\begin{tabular}{@{}llrrrrrrrrr@{}}', r'\multicolumn{11}{@{}l@{}}{(a) IoU (\%) at threshold 0.5, five folds pooled} \\', r'\toprule',
      r' & & & \multicolumn{6}{c}{HR-trained SegFormer, by input} & \multicolumn{2}{c}{Retrained} \\', r'\cmidrule(lr){4-9}\cmidrule(l){10-11}',
      r'Dataset & \makecell{Images /\\groups} & ' + ' & '.join(HA) + r' \\', r'\midrule'] + s33a + \
     [r'\bottomrule', r'\end{tabular}', r'\par\medskip',
      r'\begin{tabular}{@{}llrllc@{}}', r'\multicolumn{6}{@{}l@{}}{(b) Paired differences (IoU points), group-bootstrap intervals, and $\pm$2-point equivalence} \\', r'\toprule',
      r'Dataset & Comparison & Estimate & 95\% CI & 90\% CI & \makecell{Within $\pm$2\\(90\% CI)} \\', r'\midrule'] + s33b + \
     [r'\bottomrule', r'\end{tabular}', r'\end{threeparttable}', r'\par\smallskip', r'\begin{minipage}{\textwidth}\scriptsize\raggedright',
      r'SegFormer (segmentation\_models\_pytorch implementation) with a MiT-B2 encoder pretrained on ImageNet (24.7\,M parameters); the decoder predicts at one quarter of the input resolution and the logits are upsampled bilinearly to the input size before the loss and the threshold. '
      r'Training as for the U-Net of the main text (batch 16, $224\times224$ crops, AdamW, BCE plus Dice loss, flip test-time augmentation, threshold 0.5), except a peak learning rate of $6\times10^{-5}$ and 6,000 iterations. '
      rf"The number of iterations was selected once, before any test fold was evaluated, on {DSN['OZ']} only: folds 1--3 of the training folds of test fold 0 were used for training and fold 4 (600 images) for validation, with HR inputs only ({seltxt}); "
      rf"the rule fixed in advance was to take the setting with the highest validation IoU unless it exceeded the 3,000-iteration setting by less than 1.0 point. The selected setting ({chosen['iters']:,} iterations) was then used for all datasets, folds, and retrained models. "
      r'A 3,000-iteration model trained on test fold 0 before this selection served only to detect under-convergence and is not part of any result. '
      r'One seed (0) per fold; the retraining control was run at $\times$3 only. The augmentation-trained SegFormer baseline and the comparison under the realistic degradation are given in Table~\ref{tab:s_segformer_aug}; the single-factor degradation sweep and the UAV experiments were not repeated with SegFormer. '
      r'Information gain: SR-retrained minus bicubic-retrained; retraining gap: HR-trained segmenter with SR input minus bicubic-retrained segmenter (negative values favor retraining). '
      r'Intervals: group bootstrap with the same source-photograph groups as in the main protocol (2,000 resamples); they do not include training variability. '
      rf"Within $\pm$2: {nwithin['info_gain']} of 6 datasets for the information gain, {nwithin['cost']} of 6 for the retraining gap. The corresponding U-Net values are in the main text and in Tables~\ref{{tab:s_srbic}}, \ref{{tab:s_gain}}, and \ref{{tab:s_cost}}.",
      r'\end{minipage}', r'\end{table}', '',
      r'\begin{table}[H]\centering', r'\scriptsize', r'\setlength{\tabcolsep}{1.8pt}', r'\addtocounter{table}{-1}', r'\begin{threeparttable}',
      r'\caption{(continued) (c) SegFormer values per test fold: IoU (\%) of each input and the five paired differences (IoU points)}',
      r'\begin{tabular}{@{}lrrrrrrrrrrrrrrrr@{}}', r'\toprule',
      r' & & & \multicolumn{6}{c}{HR-trained, by input} & \multicolumn{2}{c}{Retrained} & \multicolumn{5}{c}{Differences} \\', r'\cmidrule(lr){4-9}\cmidrule(lr){10-11}\cmidrule(l){12-16}',
      r'Dataset & Fold & Images & ' + ' & '.join(HA) + r' & \makecell{SR $-$ bic.\\$\times$2} & \makecell{SR $-$ bic.\\$\times$3} & \makecell{SR $-$ unsh.\\$\times$3} & \makecell{Info.\\gain} & \makecell{Retraining\\gap} \\', r'\midrule'] + s33c + \
     [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}[flushleft]\footnotesize',
      r'\item[] Each row is one test fold (one trained model per fold and training condition); the pooled values of panels (a) and (b) accumulate the pixels of the five folds. '
      r'Fold values are given to show the variation between folds; no interval is attached to them.',
      r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}', '']

BJ = json.load(open(os.path.join(OUT, 'c3g_segformer_bins.json'), encoding='utf-8'))['bins']
BJD = json.load(open(os.path.join(OUT, 'c3l_dlv3_bins.json'), encoding='utf-8'))['bins']
BLAB6 = ['<1', '1-1.5', '1.5-2', '2-3', '3-5', '>5']
BHEAD = [r'$<$1 px', r'1--1.5 px', r'1.5--2 px', r'2--3 px', r'3--5 px', r'$>$5 px']
C1 = lambda d: '--' if d is None else (r'\makecell[l]{' + f"{d[0]:+.1f}".replace('-', r'$-$') + r'\\{}' + f"[{d[1]:+.1f}, {d[2]:+.1f}]".replace('-', r'$-$') + '}')
s34 = []
for ds in DSS:
    for s in (2, 3):
        cells = [BJ[f'{ds}.x{s}.{b}'] for b in BLAB6]
        s34.append(rf"{DSN[ds] if s == 2 else ''} & $\times${s} & Images & " + ' & '.join(f"{c['n']:,}" for c in cells) + r' \\')
        s34.append(r' & & U-Net & ' + ' & '.join(C1(c['unet']) for c in cells) + r' \\')
        s34.append(r' & & SegFormer & ' + ' & '.join(C1(c['segformer']) for c in cells) + r' \\')
        cd = [BJD[f'{ds}.x{s}.{b}'] for b in BLAB6]
        assert [c['n'] for c in cd] == [c['n'] for c in cells], (ds, s)
        s34.append(r' & & DeepLabV3+ & ' + ' & '.join(C1(c['dlv3']) for c in cd) + r' \\')
L += [r'\clearpage', r'\section*{Part A (continued): crack-width dependence of the SR gain for the three segmenters}',
      r'\begin{table}[H]\centering', r'\scriptsize', r'\setlength{\tabcolsep}{2.2pt}', r'\renewcommand{\arraystretch}{0.88}', r'\begin{threeparttable}',
      r'\caption{SR (SwinIR-S) minus bicubic upsampling per crack-width bin for the HR-trained U-Net, SegFormer, and DeepLabV3+ (IoU points, 95\% group-bootstrap interval), '
      r'with the number of test images per bin; bins defined as in Figure~2 and Table~\ref{tab:s_bins} (median crack width of the test image in LR pixels), five folds pooled, seed 0}\label{tab:s_bins_seg}',
      r'\begin{tabular}{@{}lllllllll@{}}', r'\toprule',
      r'Dataset & Scale & & ' + ' & '.join(BHEAD) + r' \\', r'\midrule'] + s34[:24] + \
     [r'\bottomrule', r'\end{tabular}', r'\end{threeparttable}', r'\end{table}', '',
      r'\begin{table}[H]\centering', r'\scriptsize', r'\setlength{\tabcolsep}{2.2pt}', r'\renewcommand{\arraystretch}{0.88}', r'\addtocounter{table}{-1}', r'\begin{threeparttable}',
      r'\caption{(continued) Crack500, DeepCrack, and QRCD}',
      r'\begin{tabular}{@{}lllllllll@{}}', r'\toprule',
      r'Dataset & Scale & & ' + ' & '.join(BHEAD) + r' \\', r'\midrule'] + s34[24:] + \
     [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}[flushleft]\footnotesize',
      r'\item[] The bin of a test image is its median ground-truth crack width in HR pixels divided by the scale factor (the same image-to-bin assignment for the three segmenters). '
      r'Bins with fewer than 30 images are given without a gain, as in Figure~2. Positive values favor SR. '
      r'The U-Net point estimates are those of Table~\ref{tab:s_bins} and Figure~2; the intervals of the three segmenters were computed here with 2,000 group-bootstrap resamples. '
      r'SegFormer and DeepLabV3+: one seed, settings as in Tables~\ref{tab:s_segformer} and \ref{tab:s_dlv3}. '
      r'Largest gain below 2 LR pixels above the gain at 2--3 LR pixels: 9, 9, and 11 of the 11 assessable combinations for the U-Net, SegFormer, and DeepLabV3+. '
      r'Criterion fixed before the SegFormer calculation (every reported bin below 2 LR pixels above every reported bin at 3 LR pixels or more, '
      r'and each of these wider bins below 1 point or with an interval containing zero): 6, 3, and 2 of 11.',
      r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}', '']

E6R = json.load(open(os.path.join(OUT, 'c3h_e6.json'), encoding='utf-8'))
E6SINGLE = ['clean', 'blur0.3', 'blur0.6', 'blur0.9', 'blur1.2', 'noise2', 'noise5', 'noise10', 'jpeg95', 'jpeg85', 'jpeg70', 'jpeg50']
E6UNSEEN = ['motion5', 'defocus1.5', 'poisson5', 'gamma0.6', 'gamma1.6']
E6NAME = {'clean': 'None', 'blur0.3': 'Blur 0.3', 'blur0.6': 'Blur 0.6', 'blur0.9': 'Blur 0.9', 'blur1.2': 'Blur 1.2',
          'noise2': 'Noise 2', 'noise5': 'Noise 5', 'noise10': 'Noise 10', 'jpeg95': 'JPEG 95', 'jpeg85': 'JPEG 85',
          'jpeg70': 'JPEG 70', 'jpeg50': 'JPEG 50', 'motion5': 'Motion blur 5', 'defocus1.5': 'Defocus 1.5', 'poisson5': 'Poisson 5',
          'gamma0.6': 'Gamma 0.6', 'gamma1.6': 'Gamma 1.6'}
E6ARM = ['bic', 'usm', 'sr', 'srft', 'aug']
E6DIFF = ['sr_usm', 'srft_usm', 'aug_sr', 'aug_srft']
D1 = lambda e: f"{e['d']:+.1f} [{e['lo']:+.1f}, {e['hi']:+.1f}]".replace('-', r'$-$')
def e6rows(dss, conds):
    out = []
    for ds in dss:
        for i, c in enumerate(conds):
            v, d = E6R['iou'][f'{ds}.{c}'], E6R['diff'][f'{ds}.{c}']
            out.append((DSN[ds] if i == 0 else '') + f' & {E6NAME[c]} & ' + ' & '.join(f'{v[a]:.1f}' for a in E6ARM) + ' & ' + ' & '.join(D1(d[k]) for k in E6DIFF) + r' \\')
        if ds != dss[-1]:
            out.append(r'\addlinespace[2pt]')
    return out
E6HEAD = [r' & & \multicolumn{5}{c}{IoU (\%) by input / segmenter} & \multicolumn{4}{c}{Paired differences (IoU points) [95\% CI]} \\', r'\cmidrule(lr){3-7}\cmidrule(l){8-11}',
          r'Dataset & Degradation & Bicubic & Unsharp & SR & \makecell{SR\\fine-tuned} & Aug & SR $-$ unsharp & \makecell{SR fine-tuned\\$-$ unsharp} & Aug $-$ SR & \makecell{Aug $-$ SR\\fine-tuned} \\', r'\midrule']
E6SPEC = r'@{}llrrrrrllll@{}'
E6NOTES = (r'\item[] $\times$3; HR-trained U-Net (seed 0) with bicubic, unsharp-mask (radius 3 HR px, amount 100\%), SwinIR-S original-weight, and SwinIR-S fine-tuned input; Aug: the augmentation-trained U-Net (seed 0) with bicubic input. '
           r'Each degradation is applied to the LR image before upsampling, one factor at a time; the other factors are absent. Blur: Gaussian, $\sigma$ in LR pixels. Noise: Gaussian, $\sigma$ in gray levels of 255. JPEG: quality factor. '
           r'Unseen types (panel b) were used neither for the SR fine-tuning nor for the augmentation: linear motion blur of length 5 LR px with a random direction per image; defocus (disk) blur of radius 1.5 LR px; Poisson noise at a photon scale of 5 (about 5 gray levels of standard deviation at gray level 128), which is stronger than the Gaussian noise range of the augmentation ($\sigma\leq4$); gamma 0.6 and 1.6. '
           r'Random quantities (noise, motion direction) are seeded by a hash of the image name, so that every input sees the same degraded LR image. '
           r'The SR fine-tuned weights are those of the main text (fine-tuned per fold on degraded pairs of the four training folds). Five folds pooled. '
           r'Intervals: percentile intervals of a group bootstrap (2,000 resamples of source photographs); single training seed and one segmenter; the CIs reflect the uncertainty over test images conditional on the trained models and do not include the variation between training runs. ')
def e6table(cap, panel, rows, notes, first=False):
    T = [r'\begin{landscape}']
    if first:
        T.append(r'\section*{Part A (continued): degradation sensitivity and unseen degradations}')
    T += [r'\begin{table}[H]\centering', r'\scriptsize', r'\setlength{\tabcolsep}{3.5pt}', r'\renewcommand{\arraystretch}{1.02}']
    if not first:
        T.append(r'\addtocounter{table}{-1}')
    T += [r'\begin{threeparttable}', rf'\caption{{{cap}}}' + (r'\label{tab:s_degsweep}' if first else ''),
          rf'\begin{{tabular}}{{{E6SPEC}}}', rf'\multicolumn{{11}}{{@{{}}l@{{}}}}{{{panel}}} \\', r'\toprule'] + E6HEAD + rows + \
         [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}[flushleft]\footnotesize', notes, r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}', r'\end{landscape}', '']
    return T
E6CAP = (r'Single-factor degradation sweep and unseen degradation types at $\times$3: IoU of the HR-trained U-Net with bicubic, unsharp-mask, SR (SwinIR-S, original weights), and SR (fine-tuned) input, '
         r'and of the augmentation-trained U-Net with bicubic input (Aug), with four paired differences and 95\% group-bootstrap intervals. (a) Single-factor sweep, two datasets per page; (b) unseen degradation types')
E6SHORT = r'\item[] Abbreviations and notes as on the first page of this table (Aug: augmentation-trained U-Net with bicubic input; blur $\sigma$ in LR px; noise $\sigma$ in gray levels; JPEG quality factor).'
E6UNN = (r'\item[] Motion blur: linear, length 5 LR px, random direction per image; Defocus: disk blur, radius 1.5 LR px; Poisson: photon scale 5 (about 5 gray levels of standard deviation at gray level 128, above the noise range of the augmentation, $\sigma\leq4$); '
         r'Gamma: brightness gamma 0.6 and 1.6. None of these types was used for the SR fine-tuning or the augmentation. Other notes as on the first page of this table.')
L += [r'\clearpage']
L += e6table(E6CAP, rf'(a) Single-factor sweep: {DSN["OZ"]}, YCD', e6rows(DSS[:2], E6SINGLE), E6NOTES, first=True)
L += e6table(r'(continued) (a) Single-factor sweep: SteelCrack, Crack500', '(a, continued) Single-factor sweep: SteelCrack, Crack500', e6rows(DSS[2:4], E6SINGLE), E6SHORT)
L += e6table(r'(continued) (a) Single-factor sweep: DeepCrack, QRCD', '(a, continued) Single-factor sweep: DeepCrack, QRCD', e6rows(DSS[4:], E6SINGLE), E6SHORT)
L += e6table(r'(continued) (b) Unseen degradation types, all six datasets', '(b) Unseen degradation types (not used for SR fine-tuning or augmentation)', e6rows(DSS, E6UNSEEN), E6UNN)

E8R = json.load(open(os.path.join(OUT, 'c3i_e8.json'), encoding='utf-8'))
E8ARM = [('hr', 'HR (reference)'), ('bic2', r'Bicubic $\times$2'), ('usm2', r'Unsharp $\times$2'), ('sir2', r'SwinIR-S $\times$2'), ('rsr2', r'Real-ESRGAN $\times$2'),
         ('bic3', r'Bicubic $\times$3'), ('usm3', r'Unsharp $\times$3'), ('sir3', r'SwinIR-S $\times$3'), ('rsr3', r'Real-ESRGAN $\times$3')]
s36 = []
for ds in ('OZ', 'QR'):
    e = E8R[ds]
    s36.append(rf"\multicolumn{{6}}{{@{{}}l}}{{{DSN[ds]}: {e['n']:,} crack-free tiles from {e['photos']:,} photographs ({e['n_kept']:,} retained in the main protocol, {e['n_new']:,} newly cut)}} \\")
    for a, name in E8ARM:
        v = e['rows'][a]
        s36.append(rf"\quad {name} & {v['all']:.1f} & [{v['lo']:.1f}, {v['hi']:.1f}] & {v['n_fa']:,} & {v['kept']:.1f} & {v['new']:.1f} \\")
    if ds == 'OZ':
        s36.append(r'\addlinespace[3pt]')
L += [r'\clearpage', r'\section*{Part A (continued): false alarms on all crack-free tiles}',
      r'\begin{table}[H]\centering', r'\footnotesize', r'\begin{threeparttable}',
      r'\caption{False-alarm rate of the HR-trained U-Net on all crack-free tiles of the two tiled datasets, by input: share of tiles with at least one predicted crack component of at least 10 pixels (\%), with 95\% photo-group bootstrap interval, '
      r'number of such tiles, and the rate on the tiles retained in the main protocol and on the newly cut tiles}\label{tab:s_crackfree_all}',
      r'\begin{tabular}{@{}lrlrrr@{}}', r'\toprule',
      r'Input & \makecell{False-alarm\\rate (\%)} & 95\% CI & \makecell{Tiles with\\false alarm} & \makecell{Retained\\subset (\%)} & \makecell{New\\subset (\%)} \\', r'\midrule'] + s36 + \
     [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}[flushleft]\footnotesize',
      r'\item[] Crack-free tiles are the $252\times252$ tiles without any annotated crack pixel after the $\times$4 downscaling of Section~III-A; the main protocol retained a random 15\% of them, and the remaining tiles were cut from the same photographs with the same procedure for this table. '
      r'Each tile was evaluated with the HR-trained U-Net (seed 0) of the fold that holds its source photograph, so that no tile is seen by the model that evaluates it; five folds. '
      r'A tile counts as a false alarm when the binarized prediction (threshold 0.5) contains at least one connected component of at least 10 pixels. '
      r'Intervals: percentile intervals of a bootstrap over source photographs (2,000 resamples). '
      r'The value of 13.4\% for Real-ESRGAN at $\times$3 on {\"O}zgenel in the submitted manuscript was the earlier evaluation of the retained subset; the re-evaluation of the same subset here gives 12.9\%, the difference arising from half-precision inference of Real-ESRGAN. '
      rf"On {DSN['OZ']} the retained and the new subset differ by at most {max(abs(v['kept'] - v['all']) for v in E8R['OZ']['rows'].values()):.1f} points from the rate on all tiles; on QRCD the retained subset ({E8R['QR']['n_kept']} tiles) gives lower rates than the new subset for every input, so the retained subset may underestimate the false-alarm rate there. "
      r'On QRCD the intervals of the inputs overlap and the HR input itself gives the highest rate, so this dataset does not separate the inputs.',
      r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}', '']

AG = json.load(open(os.path.join(OUT, 'c3k_segformer_aug.json'), encoding='utf-8'))
AJ = AG['summary']
A_ARMS = ['aug_hr', 'aug_bic{s}', 'aug_dbic{s}', 'aug_sir{s}']
H_ARMS = ['hrt_hr', 'hrt_bic{s}', 'hrt_sir{s}', 'hrt_dbic{s}', 'hrt_dusm{s}', 'hrt_dsir{s}', 'hrt_dsit{s}']
CMPA = [('gap_clean', r'\makecell[l]{SR--augmentation gap, clean LR:\\HR-trained + SR $-$ augmentation-trained + bicubic}'),
        ('gap_deg', r'\makecell[l]{SR--augmentation gap, degraded LR:\\HR-trained + SR $-$ augmentation-trained + bicubic}'),
        ('gap_deg_ft', r'\makecell[l]{SR--augmentation gap, degraded LR,\\fine-tuned SR weights}'),
        ('aug_lr_loss', r'Augmentation-trained: bicubic LR input $-$ HR input'),
        ('sr_on_aug', r'Augmentation-trained: SR input $-$ bicubic input (clean LR)')]
s37a, s37b = [], []
for ds in DSS:
    S = AJ[ds]
    for s_ in ('2', '3'):
        cells = [f"{S['iou'][k.format(s=s_)]:.1f}" if ('{s}' in k or s_ == '2') else '' for k in A_ARMS + H_ARMS]
        s37a.append((DSN[ds] if s_ == '2' else '') + rf" & $\times${s_} & " + ' & '.join(cells) + r' \\')
    for i, (k, name) in enumerate(CMPA):
        s37b.append((DSN[ds] if i == 0 else '') + f" & {name} & " + ' & '.join(f"{NUMZ(S['est'][f'{k}_x{s_}'])} {CI(*S['ci95'][f'{k}_x{s_}'])}" for s_ in ('2', '3')) + r' \\')
    s37b.append(rf" & Augmentation-trained $-$ HR-trained, both with HR input & \multicolumn{{2}}{{l}}{{{NUMZ(S['est']['aug_hr_cost'])} {CI(*S['ci95']['aug_hr_cost'])} (independent of the scale factor)}} \\")
    if ds != DSS[-1]:
        s37a.append(r'\addlinespace[2pt]'); s37b.append(r'\addlinespace[2pt]')
AK = AG['checks']
L += [r'\clearpage', r'\section*{Part A (continued): augmentation-trained SegFormer baseline}',
      r'\begin{table}[H]\centering', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}', r'\renewcommand{\arraystretch}{0.95}', r'\begin{threeparttable}',
      r'\caption{Augmentation-trained SegFormer baseline (Aug) and the HR-trained SegFormer on clean and realistically degraded LR inputs, six public datasets, five folds pooled, one seed; SR $=$ SwinIR-S: '
      r'(a) IoU (\%) of the two segmenters by input and scale factor; (b) paired differences (IoU points) with 95\% group-bootstrap confidence intervals}\label{tab:s_segformer_aug}',
      r'\begin{tabular}{@{}llrrrrrrrrrrr@{}}', r'\multicolumn{13}{@{}l@{}}{(a) IoU (\%) at threshold 0.5, five folds pooled} \\', r'\toprule',
      r' & & \multicolumn{4}{c}{Aug SegFormer, by input} & \multicolumn{7}{c}{HR-trained SegFormer, by input} \\', r'\cmidrule(lr){3-6}\cmidrule(l){7-13}',
      r'Dataset & Scale & HR & Bic. & \makecell{Deg.\\bic.} & SR & HR & Bic. & SR & \makecell{Deg.\\bic.} & \makecell{Deg.\\unsh.} & \makecell{Deg.\\SR} & \makecell{Deg. SR\\fine-tuned} \\', r'\midrule'] + s37a + \
     [r'\bottomrule', r'\end{tabular}', r'\end{threeparttable}', r'\par\smallskip', r'\begin{minipage}{\textwidth}\scriptsize\raggedright',
      r'Aug: SegFormer (MiT-B2) trained with the same scale and degradation augmentation as the augmentation-trained U-Net of the main text (Section~IV-B) and with the same schedule as the HR-trained SegFormer (6,000 iterations, peak learning rate $6\times10^{-5}$; no separate selection), five folds, seed 0. '
      r'HR-trained: the SegFormer of Table~\ref{tab:s_segformer}. Deg.: the realistic degradation of the main text (Gaussian blur, Gaussian noise, and JPEG compression applied to the LR image before upsampling; Section~III-B), with bicubic, unsharp-mask (bicubic upsampling followed by PIL UnsharpMask with radius $s$ HR px, amount 100\%, threshold 0, i.e. the default unsharp mask of the main protocol, not the tuned one), SR (original weights), and SR (weights fine-tuned per fold on degraded pairs, as in the main text) input. '
      r'The SR--Aug gap follows the definition of the main table (HR-trained segmenter with SR input minus augmentation-trained segmenter with bicubic input; negative values favor the augmentation-trained segmenter). HR values are independent of the scale factor and are printed once. '
      r'Intervals: group bootstrap with the same source-photograph groups as in the main protocol (2,000 resamples); one seed, so they do not include training variability. '
      rf"Under the degradation, the gap is negative with a CI excluding zero in all 12 dataset--scale combinations (absolute size {AK['gap_deg_abs_range_12'][0]:.1f}--{AK['gap_deg_abs_range_12'][1]:.1f} points); with the fine-tuned SR weights it stays negative at $\times$3 on all six datasets ({AK['gap_deg_ft_x3_range'][0]:+.1f} to {AK['gap_deg_ft_x3_range'][1]:+.1f}) with the CI including zero on "
      + ', '.join(DSN[d] for d in DSS if AK['gap_deg_ft_x3_ci_includes0'][d]) + '. '
      rf"SR added at most {AK['sr_on_aug_max']:.1f} points to the augmentation-trained SegFormer. The corresponding U-Net values are in the main table and in Table~\ref{{tab:s_degsweep}}; the UAV experiments and the single-factor sweep were not repeated with SegFormer.",
      r'\end{minipage}', r'\end{table}', '',
      r'\begin{table}[H]\centering', r'\scriptsize', r'\setlength{\tabcolsep}{4pt}', r'\addtocounter{table}{-1}', r'\begin{threeparttable}',
      r'\caption{(continued) (b) Paired differences (IoU points) between the augmentation-trained and the HR-trained SegFormer, with 95\% group-bootstrap CIs}',
      r'\begin{tabular}{@{}llll@{}}', r'\toprule',
      r'Dataset & Comparison & $\times$2 & $\times$3 \\', r'\midrule'] + s37b + \
     [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}[flushleft]\footnotesize',
      r'\item[] Definitions and notes as on the first page of this table. Negative values of the SR--Aug gap favor the augmentation-trained segmenter.',
      r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}', '']

DG = json.load(open(os.path.join(OUT, 'c3j_dlv3.json'), encoding='utf-8'))
DJ, DF, DQ, DSEL, DCK = DG['summary'], DG['folds'], DG['equiv_pm2'], DG['select'], DG['checks']
s38a, s38b, s38c = [], [], []
for ds in DSS:
    S = DJ[ds]
    s38a.append(rf"{DSN[ds]} & {S['n']:,} / {S['groups']:,} & " + ' & '.join(f"{S['iou'][a]:.1f}" for a in ARM9) + r' \\')
    for i, (k, name) in enumerate(CMPN):
        s38b.append((DSN[ds] if i == 0 else '') + f" & {name} & {NUMZ(S['est'][k])} & {CI(*S['ci95'][k])} & {CI(*S['ci90'][k])} & {'yes' if DQ[ds][k] else 'no'} \\\\")
    for r in DF[ds]:
        v, c = r['iou'], r['cmp']
        s38c.append((DSN[ds] if r['fold'] == 0 else '') + f" & {r['fold']} & {r['n']:,} & " + ' & '.join(f'{v[a]:.1f}' for a in ARM9) + ' & '
                    + ' & '.join(NUMZ(c[k]) for k, _ in CMPN) + r' \\')
    if ds != DSS[-1]:
        s38c.append(r'\addlinespace[2pt]')
dwithin = {k: sum(DQ[ds][k] for ds in DSS) for k, _ in CMPN}
dselrows = sorted(DSEL['results'].items(), key=lambda kv: (kv[1]['iters'], kv[1]['peak_lr']))
dseltxt = '; '.join(f"{v['iters']:,} iterations at peak learning rate {LRF(v['peak_lr'])}: {v['val_hr_iou']:.1f}\\%" for _, v in dselrows)
dchosen = DSEL['results'][DSEL['chosen']]
hrgap = DCK['hr_below_unet']
L += [r'\clearpage', r'\section*{Part A (continued): third segmenter (DeepLabV3+)}',
      r'\begin{table}[H]\centering', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}', r'\renewcommand{\arraystretch}{0.9}', r'\begin{threeparttable}',
      r'\caption{Third segmenter, DeepLabV3+ with a MobileNetV2 encoder, on the six public datasets (five folds pooled, one seed; SR $=$ SwinIR-S): '
      r'(a) IoU (\%) of the HR-trained segmenter for each input and of the two retrained segmenters at $\times$3; '
      r'(b) the five paired comparisons with 95\% and 90\% group-bootstrap confidence intervals and the $\pm$2-point equivalence verdict; (c) values per fold}\label{tab:s_dlv3}',
      r'\begin{tabular}{@{}llrrrrrrrrr@{}}', r'\multicolumn{11}{@{}l@{}}{(a) IoU (\%) at threshold 0.5, five folds pooled} \\', r'\toprule',
      r' & & & \multicolumn{6}{c}{HR-trained DeepLabV3+, by input} & \multicolumn{2}{c}{Retrained} \\', r'\cmidrule(lr){4-9}\cmidrule(l){10-11}',
      r'Dataset & \makecell{Images /\\groups} & ' + ' & '.join(HA) + r' \\', r'\midrule'] + s38a + \
     [r'\bottomrule', r'\end{tabular}', r'\par\medskip',
      r'\begin{tabular}{@{}llrllc@{}}', r'\multicolumn{6}{@{}l@{}}{(b) Paired differences (IoU points), group-bootstrap confidence intervals, and $\pm$2-point equivalence} \\', r'\toprule',
      r'Dataset & Comparison & Estimate & 95\% CI & 90\% CI & \makecell{Within $\pm$2\\(90\% CI)} \\', r'\midrule'] + s38b + \
     [r'\bottomrule', r'\end{tabular}', r'\end{threeparttable}', r'\par\smallskip', r'\begin{minipage}{\textwidth}\scriptsize\raggedright',
      r'DeepLabV3+ (segmentation\_models\_pytorch implementation) with a MobileNetV2 encoder pretrained on ImageNet (4.4\,M parameters); the decoder predicts at one quarter of the input resolution and the logits are upsampled bilinearly to the input size before the loss and the threshold. '
      r'Training as for the U-Net of the main text (batch 16, $224\times224$ crops, AdamW, peak learning rate $3\times10^{-4}$, BCE plus Dice loss, flip test-time augmentation, threshold 0.5), except 6,000 iterations. '
      rf"With the U-Net settings (3,000 iterations), the first model trained on test fold 0 of {DSN['OZ']} reached an HR-input IoU of 71.5\%, 7.4 points below the U-Net; the schedule was therefore selected once, by the procedure used for SegFormer (training on folds 1--3 of the training folds of test fold 0, validation on fold 4 with HR inputs only), "
      rf"among four candidates ({dseltxt}), with the rule fixed in advance to take the highest validation IoU unless it exceeded the current setting by less than 1.0 point. The selected setting ({dchosen['iters']:,} iterations at peak learning rate {LRF(dchosen['peak_lr'])}) was used for all datasets, folds, and retrained models; the model trained with the U-Net settings is not part of any result. "
      rf"On HR inputs, DeepLabV3+ remained below the U-Net on every dataset, by {min(hrgap.values()):.1f} ({DSN[min(hrgap, key=hrgap.get)]}) to {max(hrgap.values()):.1f} points ({DSN[max(hrgap, key=hrgap.get)]}). "
      r'One seed (0) per fold; retraining control at $\times$3 only; the realistic-degradation, augmentation, and UAV experiments were not repeated with DeepLabV3+; its crack-width dependence is in Table~\ref{tab:s_bins_seg}. '
      r'Information gain: SR-retrained minus bicubic-retrained; retraining gap: HR-trained segmenter with SR input minus bicubic-retrained segmenter (negative values favor retraining). '
      r'Intervals: group bootstrap with the same source-photograph groups as in the main protocol (2,000 resamples); they do not include training variability. '
      rf"Within $\pm$2 (90\% CI): {dwithin['info_gain']} of 6 datasets for the information gain, {dwithin['cost']} of 6 for the retraining gap (QRCD outside). "
      rf"On DeepCrack the 95\% CI of the information gain ({CI(*DJ['DC']['ci95']['info_gain'])}) extends slightly beyond $-$2 while the 90\% CI ({CI(*DJ['DC']['ci90']['info_gain'])}) lies inside the margin. "
      r'The corresponding U-Net values are in the main text and in Tables~\ref{tab:s_srbic}, \ref{tab:s_gain}, and \ref{tab:s_cost}; the SegFormer values in Table~\ref{tab:s_segformer}.',
      r'\end{minipage}', r'\end{table}', '',
      r'\begin{table}[H]\centering', r'\scriptsize', r'\setlength{\tabcolsep}{1.8pt}', r'\addtocounter{table}{-1}', r'\begin{threeparttable}',
      r'\caption{(continued) (c) DeepLabV3+ values per test fold: IoU (\%) of each input and the five paired differences (IoU points)}',
      r'\begin{tabular}{@{}lrrrrrrrrrrrrrrrr@{}}', r'\toprule',
      r' & & & \multicolumn{6}{c}{HR-trained, by input} & \multicolumn{2}{c}{Retrained} & \multicolumn{5}{c}{Differences} \\', r'\cmidrule(lr){4-9}\cmidrule(lr){10-11}\cmidrule(l){12-16}',
      r'Dataset & Fold & Images & ' + ' & '.join(HA) + r' & \makecell{SR $-$ bic.\\$\times$2} & \makecell{SR $-$ bic.\\$\times$3} & \makecell{SR $-$ unsh.\\$\times$3} & \makecell{Info.\\gain} & \makecell{Retraining\\gap} \\', r'\midrule'] + s38c + \
     [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}[flushleft]\footnotesize',
      r'\item[] Each row is one test fold (one trained model per fold and training condition); the pooled values of panels (a) and (b) accumulate the pixels of the five folds. '
      r'Fold values are given to show the variation between folds; no interval is attached to them.',
      r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}', '']

IA = json.load(open(os.path.join(OUT, 'c3o_iou_all.json'), encoding='utf-8'))
CN = {'OZ': 'Ozgenel', 'YCD': 'YCD', 'ST': 'SteelCrack', 'C5': 'Crack500', 'DC': 'DeepCrack', 'QR': 'QRCD'}
assert abs(IA['SteelCrack.x2']['bicubic'] - IA['SteelCrack.x2']['realesrgan'] - 13.5) < 0.05 and abs(IA['SteelCrack.x3']['bicubic'] - IA['SteelCrack.x3']['realesrgan'] - 13.8) < 0.05
F1 = lambda v: f'{v:.1f}'
s39a, s39b = [], []
for ds in DSS:
    for sc in (2, 3):
        c = IA[f'{CN[ds]}.x{sc}']; lab = DSN[ds] if sc == 2 else ''
        s39a.append(rf'{lab} & $\times${sc} & ' + ' & '.join(F1(c[k]) for k in ('hr', 'bicubic', 'unsharp', 'swinir_s', 'swinir_s_finetuned', 'dmnet', 'dmnet_finetuned', 'realesrgan', 'aug_hr', 'aug_bicubic', 'aug_swinir_s')) + r' \\')
        s39b.append(rf'{lab} & $\times${sc} & ' + ' & '.join(F1(c[k]) for k in ('deg_bicubic', 'deg_unsharp', 'deg_swinir_s', 'deg_swinir_s_finetuned', 'deg_dmnet', 'deg_dmnet_finetuned', 'aug_deg_bicubic'))
                    + ' & ' + ' & '.join(F1(c[k]) for k in ('deg_bicubic_fold0', 'deg_unsharp_fold0', 'deg_swinir_s_fold0', 'deg_realesrgan_fold0')) + r' \\')
L += [r'\clearpage', r'\section*{Part A (continued): IoU of every input of the main protocol}',
      r'\begin{table}[H]\centering', r'\footnotesize', r'\setlength{\tabcolsep}{3.2pt}', r'\begin{threeparttable}',
      r'\caption{IoU (\%) of every input of the main protocol on the six public datasets (five folds pooled, seed 0): (a) HR and clean LR inputs, HR-trained U-Net and augmentation-trained U-Net; (b) LR inputs with the realistic degradation, with the original and the fine-tuned SR weights}\label{tab:s_iouall}',
      r'\scriptsize', r'\setlength{\tabcolsep}{2.2pt}', r'\begin{tabular}{@{}llrrrrrrrrrrr@{}}', r'\multicolumn{13}{@{}l@{}}{(a) HR and clean LR inputs} \\', r'\toprule',
      r' & & \multicolumn{8}{c}{HR-trained U-Net} & \multicolumn{3}{c}{Augmentation-trained U-Net} \\', r'\cmidrule(lr){3-10}\cmidrule(l){11-13}',
      r'Dataset & Scale & HR & Bicubic & \makecell{Unsharp\\mask} & SwinIR-S & \makecell{SwinIR-S\\fine-tuned} & DMNet & \makecell{DMNet\\fine-tuned} & \makecell{Real-\\ESRGAN} & HR & Bicubic & SwinIR-S \\', r'\midrule'] + s39a + \
     [r'\bottomrule', r'\end{tabular}', r'\par\medskip',
      r'\scriptsize', r'\setlength{\tabcolsep}{2.2pt}', r'\begin{tabular}{@{}llrrrrrrrrrrr@{}}', r'\multicolumn{13}{@{}l@{}}{(b) LR inputs with the realistic degradation} \\', r'\toprule',
      r' & & \multicolumn{6}{c}{HR-trained U-Net, five folds} & \makecell{Augmentation-\\trained U-Net} & \multicolumn{4}{c}{HR-trained U-Net, fold 0 only} \\',
      r'\cmidrule(lr){3-8}\cmidrule(lr){9-9}\cmidrule(l){10-13}',
      r'Dataset & Scale & Bicubic & \makecell{Unsharp\\mask} & SwinIR-S & \makecell{SwinIR-S\\fine-tuned} & DMNet & \makecell{DMNet\\fine-tuned} & Bicubic & Bicubic & \makecell{Unsharp\\mask} & SwinIR-S & \makecell{Real-\\ESRGAN} \\',
      r'\midrule'] + s39b + \
     [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}[flushleft]\footnotesize',
      r'\item[] IoU accumulated over the test images of the five folds (seed 0), computed from the released per-image files; the bicubic and SwinIR-S values of the HR-trained U-Net, '
      r'the bicubic values of the augmentation-trained U-Net on clean inputs, and the degraded SR--augmentation gap equal those of Table~4 of the main text. Unsharp mask: radius $s$ HR pixels, amount 100\%. '
      r'HR values do not depend on the scale factor and are repeated in both rows. Fine-tuned: SR weights fine-tuned per fold on degraded pairs (Section~IV-C); in (a) they are applied to clean inputs (the cost of fine-tuning, Section~V-F). Real-ESRGAN was evaluated on degraded inputs on fold 0 only, and therefore the last four columns of (b) give fold 0 for '
      r'bicubic, unsharp mask, SwinIR-S, and Real-ESRGAN; they are not comparable with the five-fold columns. Differences quoted in the main text were computed before rounding. '
      r'The no-degradation row of Table~\ref{tab:s_degsweep} comes from a separate evaluation run and differs from (a) by at most 0.01 points, and therefore a few values round differently.',
      r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}', '']
UX = json.load(open(os.path.join(OUT, 'c3p_uav_extra.json'), encoding='utf-8'))
MS = lambda v: f'{np.mean(v):.1f} $\\pm$ {np.std(v, ddof=1):.1f}'
s40a = []
for sc in (2, 3):
    sy = UX['synthetic']
    s40a.append(rf'$\times${sc} & ' + ' & '.join(MS(sy[f'{m}{sc}']) for m in ('bic', 'sir', 'ldm')) + ' & '
                + ' & '.join(f"{sy[f'{m}{sc}_minus_bic'][0]:+.1f} $\\pm$ {sy[f'{m}{sc}_minus_bic'][1]:.1f}" for m in ('sir', 'ldm')) + r' \\')
PNAME = [('native|1', 'Native'), ('bicubic|2', r'Bicubic $\times$2'), ('swinir_s|2', r'SwinIR-S $\times$2'), ('dmnet|2', r'DMNet $\times$2'),
         ('swinir_s_ft|2', r'SwinIR-S fine-tuned $\times$2'), ('dmnet_ft|2', r'DMNet fine-tuned $\times$2'),
         ('bicubic|3', r'Bicubic $\times$3'), ('swinir_s|3', r'SwinIR-S $\times$3'), ('dmnet|3', r'DMNet $\times$3'),
         ('swinir_s_ft|3', r'SwinIR-S fine-tuned $\times$3'), ('dmnet_ft|3', r'DMNet fine-tuned $\times$3')]
s40b = [rf"{nm} & {UX['pooled_15_25'][k][0]:.1f} & {UX['pooled_15_25'][k][1]:.1f} \\" for k, nm in PNAME]
ALT = sorted(UX['native_recall'], key=int)
L += [r'\clearpage', r'\section*{Part B (continued): UAV values quoted in the main text}',
      r'\begin{table}[H]\centering', r'\footnotesize', r'\begin{threeparttable}',
      r'\caption{UAV component recall and precision (\%) quoted in Section~V-H: (a) bicubically downsampled 3--10\,m test tiles; (b) native test images pooled over 15, 20, and 25\,m, including the SR models fine-tuned on the LSU degradation; (c) native component recall and precision per altitude}\label{tab:s_uavextra}',
      r'\begin{tabular}{@{}lrrrrr@{}}', r'\multicolumn{6}{@{}l@{}}{(a) Downsampled 3--10\,m test tiles, component recall (mean $\pm$ standard deviation over three seeds)} \\', r'\toprule',
      r'Scale & Bicubic & SwinIR-S & DMNet & SwinIR-S $-$ bicubic & DMNet $-$ bicubic \\', r'\midrule'] + s40a + \
     [r'\bottomrule', r'\end{tabular}', r'\par\medskip',
      r'\begin{tabular}{@{}lrr@{}}', r'\multicolumn{3}{@{}l@{}}{(b) Native images, 15--25\,m pooled (mean of three seeds)} \\', r'\toprule',
      r'Input & Component recall & Component precision \\', r'\midrule'] + s40b + \
     [r'\bottomrule', r'\end{tabular}', r'\par\medskip',
      r'\begin{tabular}{@{}l' + 'r' * len(ALT) + r'@{}}', r'\multicolumn{' + str(len(ALT) + 1) + r'}{@{}l@{}}{(c) Native component recall and precision by altitude (mean of three seeds)} \\', r'\toprule',
      r'Altitude (m) & ' + ' & '.join(str(a) for a in ALT) + r' \\', r'\midrule',
      r'Recall & ' + ' & '.join(f"{UX['native_recall'][a]:.1f}" for a in ALT) + r' \\',
      r'Precision & ' + ' & '.join(f"{UX['native_precision'][a]:.1f}" for a in ALT) + r' \\', r'\bottomrule', r'\end{tabular}',
      r'\begin{tablenotes}[flushleft]\footnotesize',
      r'\item[] U-Net trained on native 3--10\,m images (Section~IV-F). (a) Test tiles of the 3--10\,m images downsampled bicubically and upsampled again, as in the main protocol of the public datasets. '
      r'(b) Counts summed over the three altitudes for each seed, then the mean of the three seeds; component recall and precision as defined in Section~IV-F (predicted components of at least 50 pixels). '
      r'Fine-tuned: SR models fine-tuned on the degradation calibrated on the LSU training images (Section~IV-F). (b) and (c) are computed from the released per-altitude counts. At 50--100\,m the precision of all inputs (native, bicubic, and the two SR models at both scales) lies between 8.9 and 17.7\%.',
      r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}', '']
L += [r'\end{document}']
import re as _re
_txt = '\n'.join(L)
_n0 = len(_re.findall(r'\binterval', _txt))
_txt = _re.sub(r'\b(bootstrap) interval(s?)\b', r'\1 confidence interval\2', _txt)
_txt = _re.sub(r'(\d+\\% )interval(s?)\b', r'\1CI\2', _txt)
_txt = _txt.replace('Intervals are percentile intervals of', 'Confidence intervals (CIs) are percentile intervals of')
_txt = _txt.replace('Intervals and $p$-values quantify', 'CIs and $p$-values quantify')
_txt = _re.sub(r'(?<![A-Za-z\\-])Intervals: ', 'CIs: ', _txt)
_txt = _txt.replace('with overlapping intervals', 'with overlapping CIs').replace('the intervals of the inputs overlap', 'the CIs of the inputs overlap')
_txt = _re.sub(r'\bthe intervals of the three segmenters\b', 'the CIs of the three segmenters', _txt)
_txt = _re.sub(r'\bno interval is attached\b', 'no CI is attached', _txt)
print('interval wording pass:', _n0, '->', len(_re.findall(r'\binterval', _txt)), 'remaining "interval" tokens (percentile intervals of ... kept as the definition of a CI)')
_H = [
 (r'\makecell{Bic.-\\retr.\\$\times$3}', r'\makecell{Bicubic-\\retrained\\$\times$3}'),
 (r'\makecell{SR-\\retr.\\$\times$3}', r'\makecell{SR-\\retrained\\$\times$3}'),
 (r'\makecell{Info.\\gain}', r'\makecell{Information\\gain}'),
 (r'\makecell{SR $-$ bic.\\$\times$2}', r'\makecell{SR $-$\\bicubic\\$\times$2}'),
 (r'\makecell{SR $-$ bic.\\$\times$3}', r'\makecell{SR $-$\\bicubic\\$\times$3}'),
 (r'\makecell{SR $-$ unsh.\\$\times$3}', r'\makecell{SR $-$\\unsharp\\$\times$3}'),
 (r'\makecell{Deg.\\bic.}', r'\makecell{Degraded\\bicubic}'), (r'\makecell{Deg.\\unsh.}', r'\makecell{Degraded\\unsharp}'),
 (r'\makecell{Deg.\\SR}', r'\makecell{Degraded\\SR}'), (r'\makecell{Deg. SR\\fine-tuned}', r'\makecell{Degraded SR\\fine-tuned}'),
 (r'\makecell{Within $\pm$2\\(90\% CI)}', r'\makecell{Within $\pm$2\\(90\% confidence\\interval)}'),
 (r'\makecell{Aug $-$ SR\\fine-tuned}', r'\makecell{Augmentation-trained\\$-$ SR fine-tuned}'),
 (r'& Aug $-$ SR &', r'& \makecell{Augmentation-\\trained $-$ SR} &'),
 (r'& \makecell{SR\\fine-tuned} & Aug &', r'& \makecell{SR\\fine-tuned} & \makecell{Augmentation-\\trained} &'),
 (r'\multicolumn{4}{c}{Aug SegFormer, by input}', r'\multicolumn{4}{c}{Augmentation-trained SegFormer, by input}'),
 (r'and of the augmentation-trained U-Net with bicubic input (Aug), with four paired differences', r'and of the augmentation-trained U-Net with bicubic input, with four paired differences'),
 (r'Augmentation-trained SegFormer baseline (Aug) and the HR-trained SegFormer', r'Augmentation-trained SegFormer baseline and the HR-trained SegFormer'),
 (r'(Aug: augmentation-trained U-Net with bicubic input; ', r'(augmentation-trained U-Net with bicubic input; '),
 ('Aug: the augmentation-trained U-Net (seed 0) with bicubic input.', 'Augmentation-trained: the augmentation-trained U-Net (seed 0) with bicubic input.'),
 ('Aug: SegFormer (MiT-B2) trained with', 'Augmentation-trained: SegFormer (MiT-B2) trained with'),
 ('Mean $\\pm$ SD', '\\makecell{Mean $\\pm$\\\\standard deviation}'),
 ('The SR--Aug gap follows', 'The SR--augmentation gap follows'), ('Negative values of the SR--Aug gap favor', 'Negative values of the SR--augmentation gap favor'),
 ('(a) ECE (\\%)', '(a) Expected calibration error (\\%)'), (r'\multicolumn{4}{c}{ECE}', r'\multicolumn{4}{c}{Expected calibration error}'),
 ('and ECE (\\%)}', 'and expected calibration error (\\%)}'), ('best threshold and ECE for the same four inputs', 'best threshold and expected calibration error for the same four inputs'),
 ('in pixel average precision (AP), with', 'in pixel average precision, with'), ('IoU points and AP points;', 'IoU points and average-precision points;'),
 ('& AP &', '& Average precision &'), ('width MAE and bias (HR pixels)', 'mean absolute width error and bias (HR pixels)'),
 (r'\multicolumn{2}{c}{Width MAE}', r'\multicolumn{2}{c}{Mean absolute width error}'), ('pixels in width MAE (', 'pixels in the mean absolute width error ('),
 ('Confidence intervals (CIs) are percentile intervals', 'Confidence intervals are percentile intervals'),
 ('True width (px)', 'True width (pixels)'),
]
for _a, _b in _H:
    assert _txt.count(_a) >= 1, ('de-abbreviation: not found', _a[:60])
    _txt = _txt.replace(_a, _b)
_txt = _txt.replace('Bic.', 'Bicubic').replace('Unsh.', 'Unsharp')
_txt = _re.sub(r'\bCIs\b', 'confidence intervals', _txt); _txt = _re.sub(r'\bCI\b', 'confidence interval', _txt)
_txt = _re.sub(r'(?<![A-Za-z])confidence intervals: ', 'Confidence intervals: ', _txt)
_txt = _txt.replace('confidence intervals and $p$-values quantify', 'Confidence intervals and $p$-values quantify')
_txt = _re.sub(r'\bSD\b', 'standard deviation', _txt); _txt = _re.sub(r'\bECE\b', 'expected calibration error', _txt)
_txt = _re.sub(r'\bAP\b', 'average precision', _txt); _txt = _re.sub(r'\bMAE\b', 'mean absolute error', _txt)
_txt = _re.sub(r'\bpx\b', 'pixels', _txt).replace('$<$1 pixels', '$<$1 pixel').replace(' 1 pixels', ' 1 pixel')
for _cap in (r'\caption{(continued) (c) SegFormer values per test fold', r'\caption{(continued) (c) DeepLabV3+ values per test fold'):
    _j = _txt.index(_cap); _i = _txt.rindex(r'\begin{table}[H]', 0, _j); _k = _txt.index(r'\end{table}', _j) + len(r'\end{table}')
    _blk = _txt[_i:_k].replace(r'\setlength{\tabcolsep}{1.8pt}', r'\setlength{\tabcolsep}{3pt}')
    _txt = _txt[:_i] + '\\begin{landscape}\n' + _blk + '\n\\end{landscape}' + _txt[_k:]
_left = sorted(set(_re.findall(r'\b(?:Aug|Bic\.|Unsh\.|Skel\.|retr\.|unsh\.|bic\.|Info\.|Deg\.|GT|ft|orig\.|deg\.|CI|CIs|SD|MAE|ECE|AP|px|MACs|GSD|TTA|Params|Interp\.)\b', _txt)))
print('abbreviations left after the pass:', _left)
for _a, _b in [('(a) expected calibration error (expected calibration error, \\%)', '(a) expected calibration error (\\%)'), ('test-time-augmentation passes. expected calibration error with', 'test-time-augmentation passes. Expected calibration error with'), ('are not separated. expected calibration error:', 'are not separated. Expected calibration error:'), ('not a deployable setting. average precision:', 'not a deployable setting. Average precision:'), ('the 1-pixels line', 'the 1-pixel line'), ('\\item[] Motion blur: linear, length 5 LR pixels,', '\\item[] In parts (a) and (b), the last two difference columns are augmentation-trained minus SR, and positive values therefore favor the augmentation-trained segmenter (the opposite sign of the SR--augmentation gap of the main table). Motion blur: linear, length 5 LR pixels,')]:
    _txt = _txt.replace(_a, _b)
_o = '``--: the 1-pixel line disappears for some offsets under anti-aliasing. '
assert _txt.count(_o) == 2
_txt = _txt.replace(_o, '', 1).replace(_o, 'A dash means that the 1-pixel line disappears for some offsets under anti-aliasing. ', 1)
for _a, _b in [('The scan covers every model of these two datasets evaluated so far; no model was retrained or excluded because of the scan. ',
                'The scan covers every model of these two datasets evaluated in this study. No model was retrained or excluded because of the scan. '),
               ('served only to detect under-convergence and is not part of any result. ', 'served only to detect under-convergence and was not used in any reported result. '),
               ('the model trained with the U-Net settings is not part of any result. ', 'the model trained with the U-Net settings was not used in any reported result. '),
               ('of the fold that holds its source photograph, so that no tile is seen by the model that evaluates it; five folds. ',
                'of the fold that holds its source photograph (five folds), and no tile was seen in training by the model that evaluated it. '),
               ('Deg.: the realistic degradation of the main text', 'Degraded: the realistic degradation of the main text')]:
    assert _txt.count(_a) == 1, ('text replacement not found', _a[:60])
    _txt = _txt.replace(_a, _b)
_txt = _txt.replace('seeded by a hash of the image name, so that every input sees', 'seeded by a hash of the image name, and every input therefore sees')
_txt = _txt.replace('(2,000 resamples); one seed, so they do not include training variability', '(2,000 resamples). With one seed, they do not include training variability')
_txt = _re.sub(r', so (?=[a-z])', ', and therefore ', _txt)
for _a, _b in [
    ('they enter the IoU through false-positive pixels only.',
     r'they enter the IoU mainly through false-positive pixels. On {\"O}zgenel, 10 of the 427 crack-free tiles contain 1--19 crack pixels; the false-alarm analyses (Tables~\ref{tab:s_multiseed}c and \ref{tab:s_crackfree_all}) use the 417 tiles without any crack pixel. All 105 crack-free tiles of QRCD contain no crack pixel.'),
    ('and therefore crack-free tiles contribute only false-positive pixels.',
     r'and therefore crack-free tiles contribute almost only false-positive pixels (10 of the 427 crack-free tiles of {\"O}zgenel contain 1--19 crack pixels).'),
    (r'the main protocol retained a random 15\% of them,',
     r'the main protocol retained 417 of them (its random 15\% of the tiles with fewer than 20 crack pixels gave 427 tiles on {\"O}zgenel, of which 10 contain 1--19 crack pixels and are not used here),'),
]:
    assert _txt.count(_a) == 1, ('text replacement not found', _a[:60])
    _txt = _txt.replace(_a, _b)
_a = 'Five folds pooled. '
assert _txt.count(_a) == 1, ('text replacement not found', _a)
_txt = _txt.replace(_a, _a + 'Positive values in the last two columns favor the augmentation-trained segmenter. ')
for _a, _b in [
    (r'At $\pm$1 the width of the 90\% confidence intervals of QRCD, YCD, and DeepCrack (1.0--2.1 points) exceeds the margin, and therefore equivalence cannot be shown there irrespective of the point estimate.',
     r'At $\pm$1, {\"O}zgenel is outside the margin in six of the eight rows.'),
    (r'All eight $\times$4 differences remain significant', r'All 12 $\times$4 differences remain significant'),
    (r'\item[] Counts are image pairs. Pairs within the same source group are excluded by construction (same fold).',
     r'\item[] Counts are image pairs among the perceptual-hash candidates (Hamming distance of at most 10); Table~\ref{tab:s_duplist} lists the pairs found by comparing the thumbnails of all image pairs. Pairs within the same source group are excluded by construction (same fold).'),
    (r'\item[] The seven {\"O}zgenel pairs are the same photographs',
     r'\item[] The pairs of this table were found by comparing the thumbnails of all image pairs of a dataset (normalised cross-correlation of at least 0.95), not only the perceptual-hash candidates of Table~\ref{tab:s_dup}, and therefore include five SteelCrack pairs that the hash pre-selection did not return. The seven {\"O}zgenel pairs are the same photographs'),
    ('The scan covers every model of these two datasets evaluated in this study. ',
     'The scan covers all 210 {\\"O}zgenel and QRCD models of the three segmenters evaluated in this study. '),
]:
    assert _txt.count(_a) == 1, ('text replacement not found', _a[:60])
    _txt = _txt.replace(_a, _b)
_RG = lambda w: '>{\\raggedright\\arraybackslash}p{' + w + '}'
for _a, _b in [
    (r'\begin{tabular}{@{}llp{2.6cm}rlllp{2.6cm}@{}}', r'\begin{tabular}{@{}ll' + _RG('2.6cm') + r'rlll' + _RG('2.6cm') + r'@{}}'),
    (r'\begin{tabular}{@{}p{2.1cm}p{1.4cm}lp{3.4cm}p{2.6cm}p{2.6cm}p{1.6cm}@{}}',
     r'\begin{tabular}{@{}' + _RG('2.1cm') + _RG('1.4cm') + 'l' + _RG('3.4cm') + _RG('2.6cm') + _RG('2.6cm') + _RG('1.6cm') + r'@{}}'),
]:
    assert _txt.count(_a) == 1, ('text replacement not found', _a)
    _txt = _txt.replace(_a, _b)
for _a, _b in [
    ('A 3,000-iteration model trained on test fold 0 before this selection served only to detect under-convergence and was not used in any reported result.',
     'An earlier 3,000-iteration model (test fold 0) was used only to check for under-convergence; it does not enter any reported result.'),
    ('); the rule fixed in advance was to take the setting with the highest validation IoU unless', '). The rule, fixed in advance, was to take the setting with the highest validation IoU unless'),
    ('), with the rule fixed in advance to take the highest validation IoU unless', '). The rule, fixed in advance, was to take the setting with the highest validation IoU unless'),
    ('comes from a separate evaluation run and differs from (a) by at most 0.01 points, and therefore a few values round differently.',
     'comes from a separate evaluation run. It differs from (a) by at most 0.01 points, and therefore a few values round differently.'),
]:
    assert _txt.count(_a) == 1, ('text replacement not found', _a[:60])
    _txt = _txt.replace(_a, _b)
assert 'it3000_lr6e-5' in SSEL['rule'] and 'it3000_lr3e-4' in DSEL['rule']
_s9 = _txt[_txt.index(r'\label{tab:s_width_binary}'):_txt.index(r'\label{tab:s_width_aa}')]
_s10 = _txt[_txt.index(r'\label{tab:s_width_aa}'):_txt.index(r'\label{tab:s_dup}')]
assert '& 1.26 \\' in _s9 and '& +0.47 &' in _s9 and '& 1.27 \\' in _s10 and '& +0.47 &' in _s10
_o = 'whereas absolute widths are underestimated by about 0.5--1 pixels.'
assert _txt.count(_o) == 2
_txt = _txt.replace(_o, r'whereas absolute widths are mostly underestimated, by up to 1.26 pixels, and overestimated by up to 0.47 pixels at 45$^\circ$.', 1)
_txt = _txt.replace(_o, r'whereas absolute widths are mostly underestimated, by up to 1.27 pixels, and overestimated by up to 0.47 pixels at 45$^\circ$.', 1)
for _a, _b, _c in [
    ('\\section*{Part A: Six public datasets}\nAll tables use',
     '\\section*{Part A: Six public datasets}\nConfidence intervals of the same comparison in different tables come from separate bootstrap runs and may therefore differ in the last digit. All tables use', 1),
    ('\\clearpage\n\\section*{Part B: Reanalysis', '\\section*{Part B: Reanalysis', 1),
    (r'On {\"O}zgenel, 10 of the 427 crack-free tiles contain 1--19 crack pixels; the false-alarm analyses (Tables~\ref{tab:s_multiseed}c and \ref{tab:s_crackfree_all}) use the 417 tiles without any crack pixel. All 105 crack-free tiles of QRCD contain no crack pixel.',
     r'On {\"O}zgenel, 10 of the 427 crack-free tiles contain 1--19 crack pixels; all 105 crack-free tiles of QRCD contain no crack pixel. The model-level false-positive scan (Table~\ref{tab:s_multiseed}c) uses the retained tiles without any crack pixel (417 on {\"O}zgenel, 105 on QRCD). The false-alarm rates of Table~\ref{tab:s_crackfree_all} use all crack-free tiles of the source photographs: 2,754 on {\"O}zgenel (the 417 retained tiles and 2,337 newly cut) and 709 on QRCD (the 105 retained tiles and 604 newly cut).', 1),
    ('& Diff. &', '& Difference &', 5),
    (r'& Equiv.\ $\pm$2 \\', r'& \makecell{Equivalent\\within $\pm$2} \\', 2),
    (r'& Holm $p$ & vs.\ oracle unsharp \\', r'& Holm $p$ & \makecell[l]{SR minus oracle\\unsharp masking} \\', 1),
    ('rlll>{\\raggedright\\arraybackslash}p{2.6cm}@{}}', 'rllll@{}}', 1),
    (r'\item[] $r$: radius in HR pixels, $p$: amount in \%;', r'\item[] $r$: radius in HR pixels, $a$: amount in \%;', 1),
    ('NCC $\\geq$', 'normalized cross-correlation $\\geq$', 3),
    ('(Hamming $\\leq$ 10)', '(Hamming distance $\\leq$ 10)', 1),
    ('\\begin{tabular}{@{}lp{2.4cm}p{2.4cm}p{3.2cm}p{3.2cm}@{}}', '\\begin{tabular}{@{}lp{2.9cm}p{2.9cm}p{3.6cm}p{3.6cm}@{}}', 1),
    ('& max $|$bias$|$ \\\\', '& \\makecell{Maximum\\\\$|$bias$|$} \\\\', 2),
    ('predicted probability $\\geq 0.47$', 'predicted probability $\\geq 7/15 \\approx 0.467$', 2),
    ('panel (b) therefore reports the bins above 0.47 separately.', 'panel (b) therefore reports the eight bins from 0.467 (7/15) upward separately.', 1),
    ('& Median & Max. &', '& Median & Maximum &', 1),
    (r'Only {\"O}zgenel and QRCD retain crack-free tiles (15\% of the tiles).',
     r'Only {\"O}zgenel and QRCD retain crack-free tiles: of the tiles with fewer than 20 crack pixels, a random 15\% is retained (Section~III-A).', 1),
    (r'Expected calibration error: 15 equal-width bins over all pixels, as in Table~\ref{tab:s_ece}.',
     r'Expected calibration error: 15 equal-width bins over all pixels, as in Table~\ref{tab:s_ece}. The best threshold of (b) is searched on a grid from 0.05 to 0.95 in steps of 0.05, whereas Table~\ref{tab:s_threshold} uses a grid of 64 equal steps; the best-threshold values of the two tables are therefore not directly comparable.', 1),
    ('it is selected on the test images themselves and is an upper bound for the fixed threshold, not a deployable setting. ',
     r'it is selected on the test images themselves and is an upper bound for the fixed threshold, not a deployable setting. Panel (b) of Table~\ref{tab:s_spectrum} uses a coarser grid (0.05 to 0.95 in steps of 0.05), and therefore its best-threshold values are not directly comparable with those of this table. ', 1),
    ('Confidence intervals: percentile intervals of a group bootstrap (2,000 resamples of source photographs); differences were computed before rounding. Last column:',
     r'Confidence intervals: percentile intervals of a group bootstrap (2,000 resamples of source photographs); differences were computed before rounding. The IoU-at-0.5 column repeats Table~\ref{tab:s_srbic} (main evaluation run); the best-threshold and average-precision values come from a second evaluation run of the same models and inputs, whose IoU differences at 0.5 agree with those of the main run to within 0.001 points. Last column:', 1),
    (r'The SwinIR-S columns and the bicubic, HR, and SwinIR-S rows of the width metrics are the values of the main text; the DMNet values were not reported there except as differences',
     r'The SwinIR-S IoU column of (a) gives the values of the main text, and the SwinIR-S values of (b), except skeleton precision, are those of Table~6 of the main text; the DMNet values were not reported there except as differences', 1),
    ('Confidence intervals: group bootstrap, 2,000 resamples of source photographs; differences were computed before rounding. (b) Skeleton recall: share of ground-truth skeleton points with a predicted skeleton pixel within 2 HR pixels; skeleton precision: the converse. Width errors are computed at the matched points only (valid width), as in the main text.',
     r'The DMNet-minus-bicubic column repeats Table~\ref{tab:s_srbic} (main evaluation run); the other values come from a second evaluation run of the same models and inputs, whose IoU differences agree with those of the main run to within 0.001 points. Confidence intervals: group bootstrap, 2,000 resamples of source photographs; differences were computed before rounding. (b) Skeleton recall: share of ground-truth skeleton pixels within 2 HR pixels of the predicted mask; skeleton precision: share of predicted skeleton pixels within 2 HR pixels of the ground-truth mask. Width errors are computed at the matched points only (valid width: a predicted skeleton pixel within 2 HR pixels), as in the main text.', 1),
    ('BCE plus Dice loss', 'binary cross-entropy plus Dice loss', 2),
    ('unless it exceeded the 3,000-iteration setting by less than 1.0 point.',
     r'unless it exceeded the setting of 3,000 iterations at peak learning rate $6\times10^{-5}$ by less than 1.0 point.', 1),
    ('unless it exceeded the current setting by less than 1.0 point.',
     r'unless it exceeded the U-Net setting (3,000 iterations at peak learning rate $3\times10^{-4}$) by less than 1.0 point.', 1),
    ('threshold 0, i.e. the default unsharp mask of the main protocol, not the tuned one)', 'threshold 0; that is, the default unsharp mask of the main protocol, not the tuned one)', 1),
    ('for each image and each RGB channel,', 'for each image and each color channel,', 1),
    ('the phase was left unchanged and the DC component was not scaled.', 'the phase was left unchanged and the zero-frequency component was not scaled.', 1),
    ('centreline', 'centerline', 2), ('pixel centre inside', 'pixel center inside', 1), ('normalised', 'normalized', 2),
    ('\\begin{tabular}{@{}llrrrrrrrrr@{}}', '\\begin{tabular}{@{}llccccccccc@{}}', 2),
    ('\\begin{tabular}{@{}llrrrrrllll@{}}', '\\begin{tabular}{@{}llcccccllll@{}}', 4),
    ('\\begin{tabular}{@{}llrrrrrrrrrrr@{}}', '\\begin{tabular}{@{}llccccccccccc@{}}', 3),
]:
    assert _txt.count(_a) == _c, ('11-21s fix', _a[:70], _txt.count(_a), _c)
    _txt = _txt.replace(_a, _b)
_i = _txt.index(r'\label{tab:s_usm}'); _k = _txt.index(r'\end{table}', _i)
_n = _txt[_i:_k].count(',p$=$'); assert _n >= 12
_txt = _txt[:_i] + _txt[_i:_k].replace(',p$=$', ', a$=$') + _txt[_k:]
_txt, _n = _re.subn(r'\((-\d+\.\d) to (-\d+\.\d)\)', lambda m: '(' + m.group(1).replace('-', '$-$') + ' to ' + m.group(2).replace('-', '$-$') + ')', _txt)
assert _n == 1, _n
_txt, _n = _re.subn(r'(\d+\.\d)\\,M parameters', r'\1 million parameters', _txt)
assert _n == 2, _n
_txt, _n = _re.subn(r'\$-\$0\.0(0?)(?![0-9])', r'+0.0\1', _txt)
print('11-21s Part A: negative zeros ->', _n)
for _w in ('---', 'Diff.', 'Thr.', 'Equiv.', 'Max.', 'NCC', 'BCE', 'i.e.', 'centre', 'normalised', 'e.g.', 'vs.', 'approx.', ', so ', 'successfully',
           'negligible', 'crucial', 'hallucinat', 'demonstrat', 'primarily'):
    assert _w not in _txt, ('11-21s left', _w)
assert not _re.search(r'\bprov(e|es|ed|ing)\b', _txt)
def _blk(lab):
    i = _txt.index('\\label{' + lab + '}'); i = _txt.rindex('\\begin{table}', 0, i)
    nx = _txt.find('\\label{tab:', _txt.index('\\label{' + lab + '}') + 10)
    k = _txt.rindex('\\end{table}', 0, nx) + len('\\end{table}') if nx > 0 else len(_txt)
    return i, k
_RGs = lambda w: '>{\\raggedright\\arraybackslash}p{' + w + '}'
for _lab, _a, _b, _c in [
    ('tab:s_usm', _RGs('2.6cm') + 'rllll@{}}', _RGs('3.7cm') + 'rllll@{}}', 1),
    ('tab:s_dup', '\\begin{tabular}{@{}lp{2.9cm}p{2.9cm}p{3.6cm}p{3.6cm}@{}}', '\\begin{tabular}{@{}l' + _RGs('3.3cm') + _RGs('3.3cm') + _RGs('3.6cm') + _RGs('3.6cm') + '@{}}', 1),
    ('tab:s_dup', r'cross-correlation $\geq$ 0.9', r'cross-correlation~$\geq$~0.9', 3),
    ('tab:s_dmnet', '\\multicolumn{2}{c}{Mean absolute width error}', '\\multicolumn{2}{c}{\\makecell[c]{Mean absolute\\\\width error}}', 1),
    ('tab:s_segformer', '\\begin{tabular}{@{}llccccccccc@{}}', '\\setlength{\\tabcolsep}{5.5pt}\\begin{tabular}{@{}llccccccccc@{}}', 1),
    ('tab:s_segformer', '\\begin{tabular}{@{}llrllc@{}}', '\\setlength{\\tabcolsep}{3pt}\\begin{tabular}{@{}llrllc@{}}', 1),
    ('tab:s_dlv3', '\\begin{tabular}{@{}llccccccccc@{}}', '\\setlength{\\tabcolsep}{5.5pt}\\begin{tabular}{@{}llccccccccc@{}}', 1),
    ('tab:s_dlv3', '\\begin{tabular}{@{}llrllc@{}}', '\\setlength{\\tabcolsep}{3pt}\\begin{tabular}{@{}llrllc@{}}', 1),
    ('tab:s_iouall', '\\setlength{\\tabcolsep}{2.2pt}\n\\begin{tabular}{@{}llccccccccccc@{}}\n\\multicolumn{13}{@{}l@{}}{(a)', '\\setlength{\\tabcolsep}{3.6pt}\n\\begin{tabular}{@{}llccccccccccc@{}}\n\\multicolumn{13}{@{}l@{}}{(a)', 1),
    ('tab:s_segformer_aug', 'including zero on {\\"O}zgenel, YCD, SteelCrack.', 'including zero on {\\"O}zgenel, YCD, and SteelCrack.', 1),
]:
    _i, _k = _blk(_lab); _t = _txt[_i:_k]
    assert _t.count(_a) == _c, ('11-21s2 fix', _lab, _a[:60], _t.count(_a))
    _txt = _txt[:_i] + _t.replace(_a, _b) + _txt[_k:]
_a = 'None of these types was used for the SR fine-tuning or the augmentation. Other notes as on the first page of this table.'
assert _txt.count(_a) == 1, ('S35 calibration anchor', _txt.count(_a))
_txt = _txt.replace(_a, _a.replace(' Other notes as', r' Calibration of the blur level of the main text (Section~III-B), on images of the official LSU training split only (the segmenter was trained on the 3--10\,m images): the share of spectral power above half the Nyquist frequency (median over 240 grayscale patches of $192\times192$ pixels from 12 images per altitude) was 0.066 for native 20\,m images and 0.250 for 10\,m images bicubically downsampled by 2 (26\%), and 0.215 for native 30\,m images (video frames) and 0.355 for 10\,m images downsampled by 3 (61\%). Gaussian blur of the downsampled images reproduced the native share at $\sigma$ of about 0.5--0.7 LR pixels (10\,m images downsampled by 2 and 3, and 6\,m images downsampled by 3). A third pair, native 30\,m images against 15\,m images downsampled by 2 (120\%), was not used because 39 of the 60 images of the official training split at 15\,m were taken with a different camera. Other notes as'))
_a = 'Criterion fixed before the SegFormer calculation'
assert _txt.count(_a) == 1, ('S34 criterion', _txt.count(_a))
_txt = _txt.replace(_a, 'Criterion fixed before the SegFormer and DeepLabV3+ results were computed')
_txt = _semi.fix_main(_txt)
open(os.path.join(PS, 'supplementary_1113.tex'), 'w', encoding='utf-8').write(_txt)
print('->', os.path.join(PS, 'supplementary_1113.tex'), len(L), 'lines')
