"""supp_text_style.py: wording rules applied to the generated supplementary text (no semicolons). Called by make_supplementary.py."""
import re

MAIN = [
 ('the six public datasets; Part~B', 'the six public datasets, and Part~B', 1),
 ('the reanalysis of the UAV evaluation; Tables~', 'the reanalysis of the UAV evaluation. Tables~', 1),
 ('every input of the main protocol; Table~\\ref{tab:s_uavextra}', 'every input of the main protocol, and Table~\\ref{tab:s_uavextra}', 1),
 ('(2,000 resamples of source photographs); $p$-values are two-sided', '(2,000 resamples of source photographs), $p$-values are two-sided', 1),
 ('bootstrap standard error; the Holm', 'bootstrap standard error, and the Holm', 1),
 ('conditional on the trained models; they do not include', 'conditional on the trained models, and they do not include', 1),
 ('two tiled datasets; they enter', 'two tiled datasets, and they enter', 1),
 ('1--19 crack pixels; all 105', '1--19 crack pixels, and all 105', 1),
 ('IoU points; positive values favor SR.', 'IoU points, and positive values favor SR.', 2),
 ('amount in \\%; the default unsharp mask', 'amount in \\%, and the default unsharp mask', 1),
 ('minus bicubic-retrained segmenter; negative values favor retraining)', 'minus bicubic-retrained segmenter, and negative values favor retraining)', 1),
 ('fold 0 only; the five-fold results', 'fold 0 only, and the five-fold results', 1),
 ('does not grow with width; because ground-truth', 'does not grow with width, and because ground-truth', 2),
 ('(perceptual hash, 64 bit; normalized cross-correlation', '(perceptual hash, 64 bit, and normalized cross-correlation', 1),
 ('(Hamming distance of at most 10); Table~', '(Hamming distance of at most 10), and Table~', 1),
 ('(re-encoded JPEGs; 84 tiles', '(re-encoded JPEGs, 84 tiles', 1),
 ('at $\\times$2 (SwinIR-S); the DeepCrack and SteelCrack pairs', 'at $\\times$2 (SwinIR-S), and the DeepCrack and SteelCrack pairs', 1),
 ('2,580 contain cracks; QRCD: 544 of which 439.', '2,580 contain cracks. QRCD: 544 of which 439.', 1),
 ('left empty in Figure~2; the group-bootstrap', 'left empty in Figure~2, and the group-bootstrap', 1),
 ('over the test images of all five folds; the segmenter is', 'over the test images of all five folds, and the segmenter is', 1),
 ('lightweight weights; the $\\times$4 LR images', 'lightweight weights, and the $\\times$4 LR images', 1),
 ('per dataset and scale; (b) mean', 'per dataset and scale, and (b) mean', 1),
 ('five folds pooled; per-pixel probability', 'five folds pooled. Per-pixel probability', 1),
 ('Point estimates only; no test is applied.', 'Point estimates only, and no test is applied.', 1),
 ('calibration of the crack pixels; panel (b) therefore', 'calibration of the crack pixels, and panel (b) therefore', 1),
 ('({\\"O}zgenel, YCD, SteelCrack on this page; Crack500, DeepCrack, QRCD on the next); (b)', '({\\"O}zgenel, YCD, and SteelCrack on this page, and Crack500, DeepCrack, and QRCD on the next), (b)', 1),
 ('combinations per seed; (c) model-level', 'combinations per seed, and (c) model-level', 2),
 ('IoU difference (points); each seed cell gives', 'IoU difference (points), and each seed cell gives', 2),
 ('with bicubic $\\times$3 input; information gain: SR-retrained minus bicubic-retrained segmenter; retraining gap:', 'with bicubic $\\times$3 input. Information gain: SR-retrained minus bicubic-retrained segmenter. Retraining gap:', 1),
 ('(2,000 resamples of source photographs; 458, 776,', '(2,000 resamples of source photographs, with 458, 776,', 1),
 ('in the order of the table), percentile; they quantify', 'in the order of the table), percentile, and they quantify', 1),
 ('between training runs; the two are reported side by side and not combined', 'between training runs, and the two are reported side by side but are not combined', 1),
 ('contain crack-free tiles; the other four datasets', 'contain crack-free tiles, and the other four datasets', 1),
 ('flagged in panel (c); the flagged models', 'flagged in panel (c), and the flagged models', 1),
 ('(main experiment): HR-trained; bicubic-, SwinIR-S-, and DMNet-retrained at $\\times$2 and $\\times$3; augmentation baseline; five folds &',
  '(main experiment): HR-trained, bicubic-, SwinIR-S-, and DMNet-retrained at $\\times$2 and $\\times$3, and augmentation baseline (five folds) &', 1),
 ('retrained at $\\times$3; {\\"O}zgenel and QRCD, five folds &', 'retrained at $\\times$3 ({\\"O}zgenel and QRCD, five folds) &', 3),
 ('augmentation-trained; {\\"O}zgenel and QRCD, five folds &', 'augmentation-trained ({\\"O}zgenel and QRCD, five folds) &', 1),
 ('over the five test folds; $^{\\dagger}$ value of a model', 'over the five test folds. $^{\\dagger}$ Value of a model', 1),
 ('(HR-trained: HR; retrained: the upsampled input of its protocol; augmentation baseline:', '(HR-trained: HR, retrained: the upsampled input of its protocol, and augmentation baseline:', 1),
 ('kept after amplitude removal; (b) IoU', 'kept after amplitude removal, and (b) IoU', 1),
 ('(a) IoU (\\%) at threshold 0.5; SR gain and shares', '(a) IoU (\\%) at threshold 0.5, and SR gain and shares', 1),
 ('SR $=$ SwinIR-S; no test is applied.', 'SR $=$ SwinIR-S, and no test is applied.', 1),
 ('(bicubic to SR, or SR to bicubic); the phase was left unchanged', '(bicubic to SR, or SR to bicubic), while the phase was left unchanged', 1),
 ('rounded to 8 bits; after this step', 'rounded to 8 bits, and after this step', 1),
 ('(IoU of SR $-$ IoU of bicubic); share kept', '(IoU of SR $-$ IoU of bicubic), and share kept', 1),
 ('global radial amplitude; local changes', 'global radial amplitude, and local changes', 1),
 ('64 equal steps; the best-threshold values', '64 equal steps, and the best-threshold values', 1),
 ('average-precision points; positive values favor SR', 'average-precision points, and positive values favor SR', 1),
 ('of that dataset and input; it is selected', 'of that dataset and input, and it is selected', 1),
 ('(2,000 resamples of source photographs); differences were computed before rounding', '(2,000 resamples of source photographs), and differences were computed before rounding', 1),
 ('2,000 resamples of source photographs; differences were computed before rounding', '2,000 resamples of source photographs, and differences were computed before rounding', 1),
 ('(main evaluation run); the best-threshold', '(main evaluation run), and the best-threshold', 1),
 ('(main evaluation run); the other values', '(main evaluation run), and the other values', 1),
 ('minus the gain at 0.5; negative values indicate', 'minus the gain at 0.5, and negative values indicate', 1),
 ('and SwinIR-S; (b) skeleton recall', 'and SwinIR-S, and (b) skeleton recall', 1),
 ('HR image (reference); Unsharp: bicubic', 'HR image (reference). Unsharp: bicubic', 1),
 ('and amount 100\\%; Tuned unsharp:', 'and amount 100\\%. Tuned unsharp:', 1),
 ('of the main text; the DMNet values were not reported', 'of the main text, and the DMNet values were not reported', 1),
 ('of the predicted mask; skeleton precision:', 'of the predicted mask. Skeleton precision:', 1),
 ('one seed; SR $=$ SwinIR-S', 'one seed, SR $=$ SwinIR-S', 3),
 ('retrained segmenters at $\\times$3; (b) the five paired', 'retrained segmenters at $\\times$3, (b) the five paired', 2),
 ('equivalence verdict; (c) values per fold', 'equivalence verdict, and (c) values per fold', 2),
 ('million parameters); the decoder predicts', 'million parameters), and the decoder predicts', 2),
 ('74.4\\%; 3,000', '74.4\\%, 3,000', 1),
 ('75.2\\%; 3,000', '75.2\\%, 3,000', 1),
 ('75.8\\%; 6,000 iterations at peak learning rate $6\\times10^{-5}$', '75.8\\%, and 6,000 iterations at peak learning rate $6\\times10^{-5}$', 1),
 ('73.1\\%; 3,000', '73.1\\%, 3,000', 1),
 ('73.0\\%; 6,000', '73.0\\%, 6,000', 1),
 ('75.8\\%; 6,000 iterations at peak learning rate $1\\times10^{-3}$', '75.8\\%, and 6,000 iterations at peak learning rate $1\\times10^{-3}$', 1),
 ('under-convergence; it does not enter', 'under-convergence, and it does not enter', 1),
 ('One seed (0) per fold; the retraining control was run at $\\times$3 only.', 'One seed (0) per fold was used, and the retraining control was run at $\\times$3 only.', 1),
 ('One seed (0) per fold; retraining control at $\\times$3 only; the realistic-degradation, augmentation, and UAV experiments were not repeated with DeepLabV3+; its crack-width',
  'One seed (0) per fold was used, and the retraining control was run at $\\times$3 only. The realistic-degradation, augmentation, and UAV experiments were not repeated with DeepLabV3+, and its crack-width', 1),
 ('in Table~\\ref{tab:s_segformer_aug}; the single-factor', 'in Table~\\ref{tab:s_segformer_aug}, and the single-factor', 1),
 ('minus bicubic-retrained; retraining gap:', 'minus bicubic-retrained. Retraining gap:', 2),
 ('(2,000 resamples); they do not include training variability', '(2,000 resamples), and they do not include training variability', 2),
 ('and training condition); the pooled values', 'and training condition), and the pooled values', 2),
 ('variation between folds; no confidence interval', 'variation between folds, and no confidence interval', 2),
 ('test images per bin; bins defined as in', 'test images per bin, with bins defined as in', 1),
 ('and Figure~2; the confidence intervals of the three', 'and Figure~2, and the confidence intervals of the three', 1),
 ('two datasets per page; (b) unseen', 'two datasets per page, and (b) unseen', 1),
 ('\\item[] $\\times$3; HR-trained U-Net', '\\item[] $\\times$3, HR-trained U-Net', 1),
 ('SwinIR-S fine-tuned input; Augmentation-trained:', 'SwinIR-S fine-tuned input. Augmentation-trained:', 1),
 ('one factor at a time; the other factors are absent', 'one factor at a time, with the other factors absent', 1),
 ('random direction per image; defocus (disk) blur of radius 1.5 LR pixels; Poisson noise', 'random direction per image, defocus (disk) blur of radius 1.5 LR pixels, Poisson noise', 1),
 ('of the augmentation ($\\sigma\\leq4$); gamma 0.6 and 1.6.', 'of the augmentation ($\\sigma\\leq4$), and gamma 0.6 and 1.6.', 1),
 ('photographs); single training seed and one segmenter; the confidence intervals reflect', 'photographs) for a single training seed and one segmenter. They reflect', 1),
 ('with bicubic input; blur $\\sigma$ in LR pixels; noise $\\sigma$ in gray levels; JPEG quality factor)', 'with bicubic input, blur $\\sigma$ in LR pixels, noise $\\sigma$ in gray levels, and JPEG quality factor)', 2),
 ('random direction per image; Defocus:', 'random direction per image. Defocus:', 1),
 ('radius 1.5 LR pixels; Poisson:', 'radius 1.5 LR pixels. Poisson:', 1),
 ('$\\sigma\\leq4$); Gamma:', '$\\sigma\\leq4$). Gamma:', 1),
 ('of Section~III-A; the main protocol retained', 'of Section~III-A, and the main protocol retained', 1),
 ('of the retained subset; the re-evaluation', 'of the retained subset, and the re-evaluation', 1),
 ('rate on all tiles; on QRCD', 'rate on all tiles, and on QRCD', 1),
 ('by input and scale factor; (b) paired differences', 'by input and scale factor, and (b) paired differences', 1),
 ('peak learning rate $6\\times10^{-5}$; no separate selection)', 'peak learning rate $6\\times10^{-5}$, with no separate selection)', 1),
 ('before upsampling; Section~III-B)', 'before upsampling, Section~III-B)', 1),
 ('amount 100\\%, threshold 0; that is, the default', 'amount 100\\%, and threshold 0, that is, the default', 1),
 ('with bicubic input; negative values favor the augmentation', 'with bicubic input, and negative values favor the augmentation', 1),
 ('0.8--13.6 points); with the fine-tuned SR weights', '0.8--13.6 points), and with the fine-tuned SR weights', 1),
 ('in Table~\\ref{tab:s_degsweep}; the UAV experiments', 'in Table~\\ref{tab:s_degsweep}, and the UAV experiments', 1),
 ('7.4 points below the U-Net; the schedule', '7.4 points below the U-Net, and the schedule', 1),
 ('and retrained models; the model trained with', 'and retrained models, and the model trained with', 1),
 ('\\ref{tab:s_cost}; the SegFormer values', '\\ref{tab:s_cost}, and the SegFormer values', 1),
 ('augmentation-trained U-Net; (b) LR inputs', 'augmentation-trained U-Net, and (b) LR inputs', 1),
 ('released per-image files; the bicubic', 'released per-image files, and the bicubic', 1),
 ('(Section~IV-C); in (a) they are applied', '(Section~IV-C), and in (a) they are applied', 1),
 ('and Real-ESRGAN; they are not comparable', 'and Real-ESRGAN, and they are not comparable', 1),
 ('3--10\\,m test tiles; (b) native', '3--10\\,m test tiles, (b) native', 1),
 ('on the LSU degradation; (c) native', 'on the LSU degradation, and (c) native', 1),
 ('the mean of the three seeds; component recall and precision as defined', 'the mean of the three seeds, with component recall and precision as defined', 1),
]
LSU = [
 ('runs per altitude); these runs are the primary', 'runs per altitude), and these runs are the primary', 1),
 ('segmenter seeds); change: SR minus bicubic', 'segmenter seeds). Change: SR minus bicubic', 2),
 ('$\\ge -2$ points; it is a screening rule', '$\\ge -2$ points, and it is a screening rule', 2),
 ('of the official split; image confidence interval:', 'of the official split. Image confidence interval:', 2),
 ('is the primary interval; conclusions rely', 'is the primary interval, and conclusions rely', 1),
 ('$\\bullet$: rule met; $\\cdot$: not met.', '$\\bullet$: rule met, $\\cdot$: not met.', 1),
 ('(as in the main text); overlap of at least 10 pixels; overlap of at least 10\\%', '(as in the main text), overlap of at least 10 pixels, and overlap of at least 10\\%', 1),
 ('applied to precision; in the last two columns', 'applied to precision, and in the last two columns', 1),
 ('$-2$-point margin; at 25', '$-2$-point margin, and at 25', 1),
 ('band at $\\times$3; selected configurations', 'band at $\\times$3, with selected configurations', 1),
 ('\\ref{tab:s_lsu_match}; any overlap with', '\\ref{tab:s_lsu_match}, and any overlap with', 1),
 ('on the native grid; mean of three seeds.', 'on the native grid, mean of three seeds.', 2),
 ('of the main text; the DMNet curves', 'of the main text, and the DMNet curves', 1),
 ('whole threshold range; at 30--40', 'whole threshold range, and at 30--40', 1),
 ('touched by the prediction; precision: fraction', 'touched by the prediction. Precision: fraction', 1),
 ('no ground-truth component; counted per', 'no ground-truth component, counted per', 1),
 ('Mean of three seeds; definitions as in', 'Mean of three seeds, with definitions as in', 1),
 ('medians of paired differences; run confidence interval', 'medians of paired differences. Run confidence interval', 1),
 ('than the bicubic width; at the remaining points', 'than the bicubic width, and at the remaining points', 1),
 ('all splits; no tiling or resizing)', 'all splits, no tiling or resizing)', 1),
 ('transform of the mask; per image the median', 'transform of the mask, and per image the median', 1),
 ('nominal altitude $H$; video frames', 'nominal altitude $H$, and video frames', 1),
 ('7--11 pixels; the five 35', '7--11 pixels, and the five 35', 1),
]

def _apply(t, rules, name):
    for old, new, n in rules:
        pat = r'\s+'.join(re.escape(w) for w in old.split(' '))
        t, k = re.subn(pat, lambda m: new, t)
        assert k == n, (name, k, n, old)
    return t

def _check(t, name):
    body = '\n'.join(l for l in t.split('\n') if not l.lstrip().startswith('%'))
    left = [body[max(0, m.start()-60):m.start()+30] for m in re.finditer(';', body)]
    assert not left, (name, left[:5])

def fix_main(t):
    i = t.index(r'\label{tab:s_usm}'); k = t.index(r'\end{tabular}', i)
    blk, n = re.subn(r'(a\$=\$\d+); (r\$=\$)', r'\1 and \2', t[i:k])
    assert n == 6, n
    t = t[:i] + blk + t[k:]
    t = _apply(t, MAIN, 'main')
    _check(t, 'main')
    return t

def fix_lsu(t):
    t = _apply(t, LSU, 'lsu')
    _check(t, 'lsu')
    return t
