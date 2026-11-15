# Settings of the UAV (LSU) evaluation

The scripts `scripts/train_unet_uav.py`, `scripts/infer_uav.py`, and `scripts/finetune_sr_uav.py` implement these settings, and their default arguments are the values given below. This file gives the settings used for the LSU UAV results of the paper (main-text Section on real UAV images, Table "Test data of the UAV evaluation", the LSU figure, Supplementary Tables S16–S27 and Figure S1). Values were taken from the scripts that produced the results.

## Data

- Dataset: LSU crack dataset (Zenodo record 22697998), UAV subset, with the official split file distributed with the dataset (columns `image_id`, `group`, `split`, `split_chunk_size`).
- Consecutive runs: within each altitude group the images are sorted by `image_id` and cut into chunks of `split_chunk_size` images (3–20). The official split assigns whole chunks to train, validation, or test. The run identifier in the released files is `<group>#<chunk index>`.
- Segmenter training data: the 3, 6, and 10 m groups. Train and validation images were cut into non-overlapping 576×576 tiles on a grid starting at the top-left corner; the remainder at the right and bottom edges was discarded. Training kept all tiles that contain crack pixels, plus up to the same number of crack-free tiles (at least two per image), chosen with a fixed random seed. This gives 352 training images and 7,115 training tiles.
- Test data: all 268 official test images at 15–100 m (`data/test_images.csv`). Each image was cut into non-overlapping 576×576 regions on the same grid, with no selection, giving 6,104 regions. Masks were binarized at value > 0.

## Inputs compared on each region

| Input | Construction |
|---|---|
| Native | the 576×576 region |
| Bicubic ×s (s = 2, 3) | the region split into s×s sub-tiles of (576/s)², each upsampled to 576×576 with PIL bicubic |
| SwinIR-S ×s | the same sub-tiles upsampled by the official lightweight SwinIR weights (DIV2K, ×2 / ×3), configured as in `main_test_swinir.py` (lightweight_sr) |
| DMNet ×s | the same sub-tiles upsampled by the official lightweight DMNet weights (`options/test_DMNetx{2,3}.yml`, `params_ema`), right and bottom reflection-padded to a multiple of 8 and cropped back |
| SwinIR-S ×s, fine-tuned; DMNet ×s, fine-tuned | as above with the fine-tuned weights (below); evaluated at 15–30 m only |

No downsampling is applied to the native UAV images: the sub-tiles of the native region are the SR inputs.

Each upsampled sub-tile is segmented at 576×576. The s×s probability maps are average-pooled by s and stitched back, so every input is scored on the same native 576×576 grid.

## Segmenter (U-Net)

- Architecture: U-Net with a ResNet-34 encoder (torchvision, ImageNet-1k weights), the same network as the U-Net of the main experiments.
- Input normalization: ImageNet mean and standard deviation.
- Loss: binary cross-entropy plus Dice.
- Optimizer: AdamW, learning rate 3×10⁻⁴, weight decay 10⁻².
  - Schedule: 500 warm-up iterations, then cosine decay to 5% of the peak.
  - Gradient clipping at norm 1.0.
- Training length: 8,000 iterations of batch 8, with gradients accumulated over 2 iterations (4,000 optimizer steps of effective batch 16).
- Precision: bfloat16 autocast.
- Augmentation: random 90° rotations and horizontal flips.
- Seeds: three training seeds (0, 1, 2).
- The weights after the last iteration are used. The validation tiles were only monitored and not used for checkpoint selection.
- Threshold: 0.5 on the sigmoid output.

## Metrics (per 576×576 region, summed over regions)

- **Components:** 8-connected components (OpenCV `connectedComponentsWithStats`) of the ground-truth mask and of the binarized prediction.
- **Component recall:** detected ground-truth components divided by ground-truth components. A ground-truth component counts as detected if any predicted pixel overlaps it.
- **Component precision:** true predicted components divided by predicted components. Only predicted components of at least 50 pixels are counted, and a predicted component is true if it overlaps a ground-truth component.
- **False alarms:** predicted components of at least 50 pixels that overlap no ground-truth component.
- **Matching sensitivity (17 configurations):**
  - Match rule:
    - any overlap (A);
    - overlap of at least 10 pixels (P);
    - overlap of at least 10% of the ground-truth component area for recall, or of the predicted component area for precision (F).
  - Minimum predicted-component area: 0, 25, 50, 100, or 200 pixels.
  - Two further configurations (A50r, A200r) also remove the small predicted components before recall.
  - The main text uses A50.
- **Skeleton coverage:** fraction of ground-truth skeleton pixels within 2 or 5 native pixels of the predicted mask.
  - Skeleton: skimage `skeletonize` of the mask.
  - Distance: OpenCV `distanceTransform`, DIST_L2, 5×5 mask.
- **Threshold sweep:** thresholds 0.1–0.9 in steps of 0.1, with the A50 rule.
- **Same-location width:** at every ground-truth skeleton point, w = (2d − 1)/s, where:
  - d is the maximum distance-transform value of the full-resolution predicted mask within 2 native pixels of the point;
  - s is the scale (s = 1 for native).
  - Points are kept only where the native, bicubic, and SR predictions of the same seed and scale all have a value.
- **Annotation band width:** w = 2·DT − 1 at the skeleton pixels of each original mask, without tiling or resizing (`scripts/brush_census.py`).

## Decision rule and intervals

- **Decision rule:** the SR input meets the rule against bicubic at the same scale when both hold:
  - the mean recall difference over the three seeds is positive and larger than its seed standard deviation;
  - the mean precision difference is at least −2 points.
  - The rule is a descriptive screening criterion, not a statistical test.
- **Bootstrap intervals:**
  - 95% percentile intervals from 2,000 resamples, with the three seeds held fixed.
  - Resampling units: consecutive runs (primary) or test images (secondary).
  - Random generator: `numpy.random.default_rng(0)`, with units sorted by name.
  - With two runs the resampling has three outcomes, so the interval is the range of the two run values and is descriptive only. With one run it is not estimable.
- **Altitude bands:** 15 m; 20–25 m; 30–40 m; 45 m; 50–100 m.

## Fine-tuning of the SR models (LSU degradation; 15–30 m test)

- **Training pairs:** HR = the 7,115 training tiles (3–10 m, 576×576). Each tile gets a fixed random stream, seeded by the CRC32 of the file name. For each tile and scale, the LR image takes one of two branches with probability 0.5:
  - **Blur branch:**
    1. PIL bicubic downsampling by s.
    2. Gaussian blur with σ ~ U(0.4, 0.8) LR pixels; anisotropic with probability 0.3 (7×7 kernel, σ scaled by U(0.7, 1.3) per axis, random angle).
    3. Gaussian noise with σ ~ U(0, 2) (8-bit scale).
    4. JPEG compression with an integer quality drawn uniformly from 70–95.

    The σ range was set where the high-frequency energy share matched native 20–30 m images.
  - **ISP branch:**
    1. PIL bicubic downsampling by s.
    2. Non-local-means denoising with h ~ U(4, 8).
    3. Unsharp masking with amount ~ U(0.3, 1.0) (Gaussian σ 1.0).
    4. JPEG compression with an integer quality drawn uniformly from 70–95.
- **Training:**
  - Starts from the official weights of each model and scale.
  - 5,000 iterations, batch 4, HR patch 192×192 (LR patch 192/s), random 90° rotations and horizontal flips.
  - Loss: L1 + 0.1 × L1 of the 2-D FFT (real and imaginary parts).
  - Optimizer: AdamW, learning rate 10⁻⁴ with cosine decay to 10⁻⁶, betas (0.9, 0.99), no weight decay.
  - EMA of the weights with decay 0.999; the EMA weights after the last iteration are used.
  - Seed 0.

## Files that are not released

The following files are not released:

- the images and masks, which are available from the dataset;
- the 576×576 tiles;
- the SR outputs and the probability maps;
- the U-Net and SR weights.

The released counts in `data/` were summed per image from the per-region counts. Recomputing the counts of the main text from the stored probability maps reproduced them to within four predicted components, and the ground-truth counts were identical. `data/maintext_counts_by_altitude.csv` holds the counts used in the main text and in the LSU figure.
