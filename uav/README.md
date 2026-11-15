# LSU (UAV) evaluation: counts, results, and scripts

This folder holds the public material for the evaluation on real multi-altitude UAV images of the LSU dataset. It contains text, CSV, JSON, and Python files only. No images, masks, SR outputs, probability maps, or model weights are included. The settings are in `SETTINGS_UAV.md`.

## data/

| File | Content |
|---|---|
| `test_images.csv` | The 268 official test images at 15–100 m, one row per image. Columns: altitude, consecutive-run identifier (`<group>#<chunk>`, the bootstrap unit) and run number within the altitude, official split, source (photo or video frame), camera from EXIF, image size, EXIF 35 mm-equivalent focal length, GSD (photos only), number of 576×576 regions, and number of ground-truth components. File names and metadata only. |
| `counts_component.csv` | Per image × seed (0–2) × input: ground-truth components, detected ground-truth components, predicted components (≥ 50 pixels), true predicted components, false-alarm components, ground-truth skeleton pixels, and skeleton pixels within 2 and 5 pixels of the prediction. Threshold 0.5, any-overlap rule. Inputs: `native`; `bicubic`, `swinir_s`, `dmnet` at scale 2 and 3; and `swinir_s_ft`, `dmnet_ft` (fine-tuned on the LSU degradation) at 15–30 m only. |
| `counts_threshold.csv` | The same component counts for thresholds 0.1–0.9 (native, bicubic, SwinIR-S, DMNet). |
| `counts_matching.csv` | The same component counts at threshold 0.5 for the 17 matching configurations. `config` codes: A = any overlap, P = overlap ≥ 10 pixels, F = overlap ≥ 10% of the component area; the number is the minimum predicted-component area; `r` = the area filter is also applied before recall. The main text uses A50. |
| `width_same_location_per_image.csv` | Same-location predicted width per image × seed × SR model × scale: number of points, median width for native, bicubic, and SR input (native pixels), median paired differences, and the numbers of points where SR is wider or narrower than bicubic. |
| `brush_census.csv` | Annotation band width of all 2,403 original UAV masks (3–100 m, all splits; no tiling or resizing): median and quartiles of 2·DT − 1 at skeleton pixels, with source, camera, and run. |
| `maintext_counts_by_altitude.csv` | The counts per altitude and seed used in the main text and in the LSU figure (including the fine-tuned SR inputs at 15–30 m). |

All counts are summed over the 576×576 regions of an image; every reported percentage is a ratio of summed counts.

The per-image counts were recomputed from stored probability maps. Summed by altitude they match `maintext_counts_by_altitude.csv` exactly in the ground-truth counts and within four predicted components otherwise. The rows of the fine-tuned inputs come from a separate inference run; summed by altitude they differ from the main-text counts by at most two components.

## results/

| File | Content | Used for |
|---|---|---|
| `results_u2.json` | Per-seed differences (SR minus bicubic), decision rule, and run- and image-level bootstrap intervals for single altitudes and altitude bands | Tables S16–S18, LSU figure (c, f), main text |
| `results_u3.json` | Recall and precision differences and the rule outcome for the 17 matching configurations | Tables S19, S20 |
| `results_u4.json` | Skeleton coverage within 2 and 5 pixels | Tables S21, S22 |
| `results_u5.json` | Recall, precision, and false alarms per image and per megapixel for thresholds 0.1–0.9 | Tables S23–S25, Figure S1 |
| `results_u6.json` | Same-location predicted width, with run-level intervals | Table S26 |
| `brush_census_summary.json` | Annotation band width by altitude and source | Table S27, Section on LSU in the main text |
| `gt_band_width_tiles.json` | Band width of the ground-truth masks at skeleton points on test regions (150 per altitude) and on the training tiles (400) | Table S27 note, Table S26 discussion |

`results_u6.json` was computed from point-level widths taken from the probability maps, which are not released. Its per-image summary is in `data/width_same_location_per_image.csv`.

## scripts/

The scripts need Python 3.10 or later with numpy and matplotlib. `brush_census.py` additionally needs opencv-python, scikit-image, and Pillow. Run them from this folder.

| Script | Output |
|---|---|
| `lsu_recompute.py` | Recomputes `results_u2`–`results_u5` and `brush_census_summary` from `data/` into `results_recomputed/`, compares them with `results/`, and prints the 50–100 m recall difference with its run-level interval |
| `make_supp_tables_lsu.py` | Supplementary Tables S16–S27 as a standalone LaTeX file (`supplementary_lsu.tex`; numbered S1–S12 there, in the same order) |
| `make_fig_lsu.py` | Main-text LSU figure (`fig9_lsu_altitude`) and Figure S1 (`fig_lsu_pr_1113`), PDF and PNG, in `figures_out/` |
| `make_tab_lsu_data.py` | Main-text table of the UAV test data (`tab_lsu_data.tex`) |
| `brush_census.py` | `data/brush_census.csv` from the original dataset (`--data-root`, `--split-csv`) |
| `lsu_common.py` | Shared loaders, decision rule, and bootstrap |
| `train_unet_uav.py` | `tiles`: cuts the 576×576 training and validation tiles of the 3–10 m images (352 images, 7,115 training tiles); `train`: trains the U-Net for one seed and saves the weights after the last iteration |
| `infer_uav.py` | Segments test images with native, bicubic, and SR inputs (s² sub-tiles → upsampling → segmentation → average-pooled back to the native grid) and writes per-image counts with the columns of `data/counts_component.csv` |
| `finetune_sr_uav.py` | `pairs`: builds the LR/HR pairs with the LSU degradation; `finetune`: fine-tunes an SR model on them |
| `uav_core.py` | U-Net definition, region grid, component counts, skeleton coverage, and loading of external SR models |

### Training and inference

`train_unet_uav.py`, `infer_uav.py`, and `finetune_sr_uav.py` additionally need PyTorch, torchvision, opencv-python, scikit-image, and Pillow. All paths are arguments, and `--help` lists them. No SR model code or weights are included. An SR model is passed as `FILE.py:FUNCTION` together with a checkpoint path. `FUNCTION(scale, checkpoint)` must return a torch module that maps an RGB batch in [0, 1] of shape (B, 3, h, w) to (B, 3, scale·h, scale·w). Alternatively, precomputed SR sub-tiles can be read with `--sr-tiles`.

Example (three seeds, SwinIR-S through a user-written builder):

```
python scripts/train_unet_uav.py tiles --data-root LSU --split-csv LSU/split.csv --tiles tiles_uav
python scripts/train_unet_uav.py train --tiles tiles_uav --seed 0 --out runs/seed0      # also seeds 1 and 2
python scripts/infer_uav.py --data-root LSU --split-csv LSU/split.csv \
    --unet runs/seed0/last.pt runs/seed1/last.pt runs/seed2/last.pt \
    --sr swinir_s 2 my_sr.py:build swinir_s_x2.pth --sr swinir_s 3 my_sr.py:build swinir_s_x3.pth --out counts.csv
python scripts/finetune_sr_uav.py pairs --tiles tiles_uav/train/img --pairs pairs_uav
python scripts/finetune_sr_uav.py finetune --pairs pairs_uav --scale 2 --builder my_sr.py:build \
    --init-ckpt swinir_s_x2.pth --out ft/swinir_s_x2
```

To fine-tune DMNet, use a DMNet builder and the DMNet weights. In `infer_uav.py`, the fine-tuned models are passed the same way, for example `--sr swinir_s_ft 2 my_sr.py:build ft/swinir_s_x2/last.pth`.

**Check against the released counts.** `infer_uav.py` was run on three test images (UAV_20m__000016, UAV_50m__000032, UAV_100m__000054) with the weights of the paper, for all inputs and seeds:

- SwinIR-S and the fine-tuned SwinIR-S were run through a builder.
- DMNet was read as precomputed sub-tiles.
- The native regions were read from the region files of the paper's run (`--native-tiles`).

Result:

- The ground-truth counts were identical.
- The predicted-component counts differed by at most 1, and the skeleton counts by at most 2 of up to 11,948 points.
- 55 of 78 image × seed × input rows were identical.

These differences come from GPU arithmetic: they remain when the input images are identical (DMNet sub-tiles), and a repeated run with the same script gives the same output. When the JPEG images are decoded with the current Pillow (11.3) instead, the decoded pixels differ from the paper's region files by up to 5 gray levels (mean below 0.05). The counts then differ by up to 4 predicted components and 27 skeleton points.

`train_unet_uav.py tiles --list-only` selects the same 7,115 training tiles as in the paper. The U-Net was not retrained for this release; training and fine-tuning were only run for a few iterations to check that they work.

`finetune_sr_uav.py pairs` reproduces the HR tiles exactly. Its LR images differ from the paper's pairs by 0.03–0.7 gray levels on average (at most 13), from differences between library versions (JPEG coding).

To reproduce:

```
python scripts/lsu_recompute.py
python scripts/make_supp_tables_lsu.py --results results_recomputed
python scripts/make_fig_lsu.py --results results_recomputed
python scripts/make_tab_lsu_data.py
```

Expected output of the first command (last lines):

```
SwinIR-S minus bicubic, component recall, 50-100 m (run-level 95% interval, 2,000 resamples):
  x2: dR +6.1 [+4.3, +8.0] points, ...
  x3: dR +8.3 [+7.2, +9.6] points, ...
```
