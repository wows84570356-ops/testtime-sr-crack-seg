# Test-time super-resolution as a scale adapter for crack segmentation — data and code release

This repository accompanies the manuscript *Test-time super-resolution as a scale adapter for crack segmentation: an
evaluation on six public datasets and multi-altitude UAV imagery* (IEEE Access, under review). It contains the per-image
results behind every number of the paper and of its supplementary material, the source values and scripts of the
supplementary tables, and clean re-implementations of the preprocessing, training, inference, metric and statistics code.
No image data and no model weights are redistributed: all datasets are public (`SOURCES.md`), and the SR models are
third-party models identified by their checkpoint file names and SHA-256 prefixes.

## Contents

| Path | What it is |
|---|---|
| `folds/<Dataset>_folds.csv` | every image used (tile or crop name), its source group (the resampling unit of the bootstrap), fold index (0–4), size, median ground-truth crack width (HR px) and a crack-free flag |
| `folds/cross_fold_near_duplicates.csv` | near-duplicate image pairs found by the perceptual-hash audit (Tables S11–S12) |
| `results/per_image/hr_trained_unet/<Dataset>.csv` | HR-trained U-Net, five folds (seed 0) plus fold 0 with seeds 1 and 2; one row per image × input (hr, bicubic, Lanczos, unsharp, SwinIR-S, DMNet, their fine-tuned versions, and the degraded-input versions); split by dataset to stay below the file-size limit |
| `results/per_image/retrained_unet.csv` | U-Nets retrained on bicubic-, SwinIR-S- or DMNet-upsampled images (five folds, seed 0) |
| `results/per_image/augmentation_trained_unet.csv` | scale/degradation-augmentation-trained U-Net (five folds, seed 0) |
| `results/per_image/*_skeleton_eval.csv` | the probability-level evaluation run: adds skeleton-precision counts and the Real-ESRGAN and tuned-unsharp inputs |
| `results/per_image/revision/unet_seeds_1_2.csv` | **revision:** HR-trained, bicubic-retrained and SR-retrained U-Net at ×3 with seeds 1 and 2, six datasets, five folds (Table S29) |
| `results/per_image/revision/segformer.csv` | **revision:** SegFormer (MiT-B2) HR-trained (all inputs, ×2 and ×3), bicubic-retrained ×3 and SR-retrained ×3; six datasets, five folds, seed 0 (SegFormer table of the paper, Tables S33–S34) |
| `results/per_image/revision/hr_trained_unet_x4.csv` | **revision:** HR-trained U-Net at ×4 with bicubic, unsharp and SwinIR-S inputs (Table S15) |
| `results/per_image/revision/calibration_bins.csv` | **revision:** 15-bin probability histograms per dataset, fold and input for the ECE of Table S28 |
| `results/per_image/revision/spectrum_matching_*.csv` | **revision:** fold-level sums for the spectrum-matching control of Table S30 (IoU at 0.5, threshold sweep, calibration bins) |
| `results/per_image/revision/degradation_sweep.csv.gz` | **revision:** per-image counts for the 17 degradation conditions × 5 inputs of Table S35 (gzip-compressed CSV; `pandas.read_csv` reads it directly) |
| `results/per_image/revision/crackfree_all_tiles.csv` | **revision:** every crack-free tile of Özgenel and QRCD (retained and newly cut), its fold and source photograph, and the predicted pixels and components of ≥ 10 px under nine inputs (Table S36) |
| `results/per_image/revision/crackfree_new_tiles.csv` | **revision:** list of the newly cut crack-free tiles (name, fold, source photograph) |
| `results/per_image/revision/crackfree_model_scan.csv` | **revision:** model-level scan of false-positive pixels on crack-free tiles (Table S29c) |
| `results/per_image/revision/deeplabv3plus/deeplabv3plus.csv` | **revision:** DeepLabV3+ (MobileNetV2 encoder) HR-trained (all inputs, ×2 and ×3), bicubic-retrained ×3 and SR-retrained ×3; six datasets, five folds, seed 0, same columns as `segformer.csv`; `summary.json` in the same folder holds the pooled values and bootstrap intervals (DeepLabV3+ block of the segmenter table of the paper, Table S38) |
| `results/per_image/revision/segformer_augmentation/` | **revision:** `segformer_augmentation_trained.csv` (augmentation-trained SegFormer: HR, bicubic, SwinIR-S and degraded-bicubic inputs at ×2 and ×3) and `segformer_hr_trained_degraded.csv` (HR-trained SegFormer on the realistic degradation: bicubic, unsharp, SwinIR-S original and fine-tuned weights at ×2 and ×3); six datasets, five folds, seed 0; same columns as `segformer.csv`; `summary.json` holds the pooled values and bootstrap intervals (Table S37) |
| `stats/main_tables/` | Holm-corrected p-values, equivalence sensitivity, SR-minus-tuned-unsharp, width-estimator validation and dataset audit (markdown and JSON; Tables S1–S13) |
| `stats/supplementary/` | the source values of Supplementary Tables S14–S40 as JSON/markdown, and `supplementary.pdf` |
| `stats/scripts/` | the scripts that computed the supplementary tables (see "Scripts" below) |
| `code/` | `prepare_data.py`, `train_unet.py`, `infer_eval.py`, `metrics.py`, `stats.py`, `reproduce.py`, and the revision modules `models_segformer_deeplab.py`, `spectrum_matching.py`, `degradations.py`, `crackfree_tiles.py`, `cost_benchmark.py`; `code/selection/` (iteration-selection records), `code/cost/` (raw cost measurements) |
| `uav/` | UAV (LSU) evaluation: per-image component counts per seed and input (`uav/data/`; for the SR models fine-tuned on the LSU degradation only component counts and skeleton coverage at 15–30 m), the results JSON behind Tables S16–S27 and Figure S1 (`uav/results/`), the scripts that recompute Tables S16–S25 and S27 from the CSV files, and the training, inference and SR fine-tuning scripts of the UAV part (`uav/scripts/`: `train_unet_uav.py`, `infer_uav.py`, `finetune_sr_uav.py`, `uav_core.py`), plus `SETTINGS_UAV.md`; see `uav/README.md` |
| `SETTINGS.md` | all training / inference hyper-parameters, including the second and third segmenters and the revision experiments |
| `SOURCES.md` | dataset downloads and versions, SR checkpoints (file names and SHA-256), software versions |

## Per-image CSV columns
Common columns: `dataset, segmenter_training, fold, seed, image, input`.
`segmenter_training` ∈ {`hr_trained`, `retrained_<input>`, `augmentation_trained`}; `input` = `<method>_x<s>` with method ∈
{bicubic, lanczos, unsharp, unsharp_tuned, swinir_s, dmnet, swinir_s_finetuned, dmnet_finetuned, realesrgan}, prefix
`degraded_` = blur + noise + JPEG applied to the LR image first, `hr` = original resolution; the spectrum-matching files add
`bicubic_with_sr_amplitude_x<s>` and `swinir_s_with_bicubic_amplitude_x<s>`.

Main nine-column metric rows (`hr_trained_unet/*.csv`, `retrained_unet.csv`, `augmentation_trained_unet.csv`,
`revision/unet_seeds_1_2.csv`, `revision/segformer.csv`, `revision/deeplabv3plus/deeplabv3plus.csv`, `revision/hr_trained_unet_x4.csv`):
`intersection_px, union_px, pred_px, gt_px` — pixel counts at probability threshold 0.5; dataset IoU = Σintersection / Σunion;
`gt_skeleton_hit_px / gt_skeleton_px` — skeleton recall (ground-truth skeleton pixels within 2 px of the prediction);
`pred_mean_width_px, gt_mean_width_px, gt_median_width_px` — mean / median local width (2d−1) of the predicted and ground-truth masks.

`*_skeleton_eval.csv`: `intersection_px, union_px, pred_px, gt_px, gt_skeleton_hit_px, gt_skeleton_px, pred_skeleton_hit_px,
pred_skeleton_px, pred_skeleton_in_gt_px, gt_skeleton_in_pred_px, pred_mean_width_px, pred_components_ge10px`.

`revision/calibration_bins.csv` and `spectrum_matching_calibration_bins.csv`: `bin` (0–14, equal width over [0, 1]),
`n_pixels, sum_prob, n_crack_pixels`; ECE = Σ|n_crack_pixels − sum_prob| / Σn_pixels.
`revision/spectrum_matching_iou.csv`: `intersection_px, union_px, gt_px` per dataset, fold and input (five folds pooled =
Table S30a); `spectrum_matching_thresholds.csv`: `threshold, tp_px, pred_px` (IoU at a threshold = tp / (pred + gt − tp)).
`revision/degradation_sweep.csv.gz`: `condition` (none, blur_0.3 … jpeg_50, motion_blur_5, defocus_1.5, poisson_5, gamma_0.6,
gamma_1.6; definitions in `code/degradations.py`) and `intersection_px, union_px, pred_px, gt_px`.
`revision/crackfree_all_tiles.csv`: `subset` (retained in the main protocol / new), `source_group`, `pred_px`,
`pred_components_ge10px`; false-alarm rate = share of tiles with `pred_components_ge10px ≥ 1`.
`revision/crackfree_model_scan.csv`: one row per trained model (`model` = unet / segformer, protocol, fold, seed, input);
`fp_crackfree_share` = false-positive pixels on crack-free tiles / all false-positive pixels of the model.

Row counts (checked automatically when the package was built):
| File | Rows |
|---|---|
| `folds/Crack500_folds.csv` | 3,364 |
| `folds/DeepCrack_folds.csv` | 527 |
| `folds/Ozgenel_folds.csv` | 3,007 |
| `folds/QRCD_folds.csv` | 544 |
| `folds/SteelCrack_folds.csv` | 4,355 |
| `folds/YCD_folds.csv` | 776 |
| `folds/cross_fold_near_duplicates.csv` | 48 |
| `results/per_image/augmentation_trained_unet.csv` | 339,471 |
| `results/per_image/augmentation_trained_unet_skeleton_eval.csv` | 187,999 |
| `results/per_image/hr_trained_unet/Crack500.csv` | 123,552 |
| `results/per_image/hr_trained_unet/DeepCrack.csv` | 20,061 |
| `results/per_image/hr_trained_unet/Ozgenel.csv` | 113,805 |
| `results/per_image/hr_trained_unet/QRCD.csv` | 20,628 |
| `results/per_image/hr_trained_unet/SteelCrack.csv` | 164,619 |
| `results/per_image/hr_trained_unet/YCD.csv` | 29,376 |
| `results/per_image/hr_trained_unet_skeleton_eval.csv` | 187,999 |
| `results/per_image/retrained_unet.csv` | 253,617 |
| `results/per_image/revision/calibration_bins.csv` | 3,150 |
| `results/per_image/revision/crackfree_all_tiles.csv` | 31,167 |
| `results/per_image/revision/crackfree_model_scan.csv` | 170 |
| `results/per_image/revision/crackfree_new_tiles.csv` | 2,941 |
| `results/per_image/revision/deeplabv3plus/deeplabv3plus.csv` | 138,303 |
| `results/per_image/revision/degradation_sweep.csv.gz` | 1,068,705 |
| `results/per_image/revision/hr_trained_unet_x4.csv` | 50,292 |
| `results/per_image/revision/segformer.csv` | 138,303 |
| `results/per_image/revision/segformer_augmentation/segformer_augmentation_trained.csv` | 88,011 |
| `results/per_image/revision/segformer_augmentation/segformer_hr_trained_degraded.csv` | 100,584 |
| `results/per_image/revision/spectrum_matching_calibration_bins.csv` | 3,600 |
| `results/per_image/revision/spectrum_matching_iou.csv` | 240 |
| `results/per_image/revision/spectrum_matching_thresholds.csv` | 4,560 |
| `results/per_image/revision/unet_seeds_1_2.csv` | 276,606 |
| `uav/data/brush_census.csv` | 2,403 |
| `uav/data/counts_component.csv` | 6,324 |
| `uav/data/counts_matching.csv` | 95,676 |
| `uav/data/counts_threshold.csv` | 50,652 |
| `uav/data/maintext_counts_by_altitude.csv` | 258 |
| `uav/data/test_images.csv` | 268 |
| `uav/data/width_same_location_per_image.csv` | 3,192 |

Terminology: the revised manuscript calls the IoU of the HR-trained segmenter with SR input minus that of the bicubic-retrained segmenter the **retraining gap** (negative values favor retraining). JSON keys such as `cost`, `cost_not_retrain` and `F4_cost` in `stats/` refer to this quantity.

## Reproducing a number
Without any image or model:
```
cd code
python reproduce.py            # Özgenel ×3 SR−bicubic (+8.3), SegFormer QRCD ×3 (+4.5), Özgenel crack-free Real-ESRGAN (12.9%)
python reproduce.py --all      # SR−bicubic for every dataset and scale, and for U-Net seeds 1 and 2
python stats.py --csv ../results/per_image/hr_trained_unet/Ozgenel.csv --folds ../folds --dataset Ozgenel \
    --holm swinir_s_x3:bicubic_x3,swinir_s_x2:bicubic_x2
```
`stats.py` prints the paired IoU difference, the 95% and 90% group-bootstrap intervals (2,000 resamples of source groups),
the normal-approximation p, the Holm-corrected p within the family given, and the TOST verdicts for margins 1–3 points
(bootstrap seeds differ from the paper's run, so interval end-points move by a few hundredths). `python metrics.py` runs a
self-test of the width estimator and matching procedure; `spectrum_matching.py`, `degradations.py`, `crackfree_tiles.py`
and `models_segformer_deeplab.py` each have a `__main__` self-test.

## Scripts of the supplementary tables (`stats/scripts/`)
These are the scripts that produced `stats/supplementary/*.json` from the raw result tree of the experiments (per-image
`.npz` files, metadata, and the manuscript's data files). They are included as the exact record of the computation; two
environment variables replace the machine-specific paths they used (`TTSR_RESULTS_ROOT` = root of the raw result tree,
`TTSR_PAPER_SRC` = folder of the manuscript data files, `TTSR_LSU_ROOT` = root of the UAV dataset and its result files) and read and write their JSON files in `stats/supplementary/`. They cannot be re-run from this repository alone, because the
raw tree and the manuscript folder are not part of it; the released CSV files contain the same per-image counts in long
format, and `code/reproduce.py` / `code/stats.py` recompute the headline numbers from them.
`make_supplementary.py` assembles `supplementary.pdf` from the JSON files and the UAV tables (`uav/`); it also reads two
tables of the calibration and spectrum-matching controls (`reports/calibration_tables.md`, `reports/spectrum_matching_tables.md`), which are not part of this release.

## Scope and known limitations of the release
* The UAV (LSU) part releases per-image component counts, the scripts that recompute Tables S16–S25 and S27 from them, and the training, inference and SR fine-tuning scripts (all paths are arguments; SR models are passed as a builder function plus a checkpoint). Probability maps and point-level widths are not released, so the run-level intervals of the same-location width comparison (Table S26, `results_u6.json`) cannot be recomputed from the CSV files. `uav/README.md` documents a check of `infer_uav.py` against the released counts: ground-truth counts are identical and predicted components differ by at most one from GPU non-determinism; decoding the JPEG images with a different Pillow version changes the counts by a few components, so `--native-tiles` reads the region files of the paper's run instead.
* Training was run on one NVIDIA RTX 5090 with the environments listed in `SOURCES.md`; `train_unet.py` reproduces the
  recipe, but bit-identical weights are not expected across GPUs or driver versions.
* The SR models are third-party; this package gives their exact checkpoints (file names, SHA-256) and the inference and
  fine-tuning settings, not the model code or the fine-tuned weights.
* Real-ESRGAN was evaluated with the HR-trained U-Net on all five folds for clean LR inputs and on all crack-free tiles; on
  degraded inputs on fold 0 only; it was not fine-tuned and not used in the retraining, augmentation or UAV comparisons.
* Names of models that are not part of the paper do not appear anywhere in this package (checked automatically, including
  file names, column names and script comments); no personal data or machine-specific paths are included (checked).

## License and citation
Code: MIT (`LICENSE`). Result tables: CC BY 4.0 (`LICENSE-DATA`). Citation: `CITATION.cff` (paper under review).
