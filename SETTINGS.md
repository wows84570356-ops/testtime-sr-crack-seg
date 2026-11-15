# Training and inference settings (one place for every hyper-parameter mentioned or omitted in the paper)

## Segmenter (all protocols)
| Item | Value |
|---|---|
| Architecture | U-Net: torchvision ResNet34 encoder (IMAGENET1K_V1 weights), decoder blocks conv3×3-BN-ReLU ×2 with channels 256/128/64/64/32, bilinear upsampling, 1×1 output head (`code/train_unet.py`) |
| Iterations / batch / crop | 3,000 / 16 / 224×224 random crops from the training images of the four training folds |
| Augmentation | random 90° rotation, horizontal flip (p 0.5), brightness/contrast jitter (× U[0.8, 1.2] + U[−0.08, 0.08]); ImageNet mean/std normalization |
| Optimiser | AdamW, peak lr 3e-4, weight decay 1e-2; 200-iteration linear warm-up, cosine decay to 5% of the peak |
| Loss | BCE-with-logits + soft Dice (smoothing 1) |
| Precision | fp16 autocast with GradScaler |
| Seeds | 0 on all folds for every protocol; seeds 1 and 2 on fold 0 for all protocols (Table S8) and on all five folds for the HR-trained, bicubic-retrained and SR-retrained U-Net at ×3 (Table S29); `random`, `numpy`, `torch` seeded identically |
| Model selection | none: the weights after the last iteration are used (no validation-based selection) |
| Protocols | `hr`: HR images; `bicubic_x{s}`, `swinir_s_x{s}`, `dmnet_x{s}`: training images downsampled by s and upsampled by that method (same pipeline as at test time); `aug`: HR crops with the augmentation below |
| Augmentation-trained baseline | with p 0.8 the crop is downscaled by s ~ U[1, 4] (PIL bicubic), then each with p 0.5: Gaussian blur σ ~ U[0.2, 1.2] LR px, Gaussian noise σ ~ U[0, 4]/255, JPEG quality ~ U[60, 95]; upscaled back with a random kernel (bicubic / bilinear / Lanczos) |

## Inference
| Item | Value |
|---|---|
| Padding | reflect padding to a multiple of 32; output cropped back |
| Test-time augmentation | logits of the image and of its horizontal flip are summed |
| Threshold | logit 0 (probability 0.5) for the main tables; IoU at the best global threshold and AP are computed from 64-bin probability histograms |
| Non-learned inputs | PIL `resize` to the HR size with `Image.BICUBIC` or `Image.LANCZOS`; unsharp = bicubic + PIL `UnsharpMask(radius = s, percent = 100, threshold = 0)`; tuned unsharp: radius ∈ {0.5, 1, 2}·s HR px and amount ∈ {50, 100, 200, 300, 500, 800}% chosen on the four training folds of each test fold (the setting with the highest IoU on those folds) |
| Degradation of LR test images | Gaussian blur σ 0.6 LR px → Gaussian noise σ 2/255 (seeded per image) → JPEG quality 85 |

## Metrics (`code/metrics.py`)
Pixel IoU accumulated over all test images of a dataset; skeleton recall/precision with a 2-px tolerance (dilation of the
other mask, twice, cross structuring element); local width 2d−1 at skeleton pixels; width error at ground-truth skeleton
points whose nearest predicted-skeleton pixel is within 2 px (Euclidean); MAE / bias over matched points only, together
with the matched fraction.

## Statistics (`code/stats.py`)
Paired differences on the same test images; group-level bootstrap (source photographs / images, 2,000 resamples,
percentile intervals 95% and 90%); two-sided p from a normal approximation with the bootstrap SE; Holm correction within
each family of 12 dataset×scale comparisons per SR model; equivalence = 90% interval inside ±2 IoU points (TOST, α 0.05),
with ±1, ±1.5 and ±3 reported as sensitivity. The intervals quantify sampling uncertainty conditional on the trained models.

## Second and third segmenters (revision)
Both are trained with the U-Net loop of `code/train_unet.py` line by line (random 224×224 crops, 90° rotations and
horizontal flips, brightness jitter, batch 16, BCE + soft Dice, fp16 autocast, 200-iteration warm-up then cosine decay
to 5% of the peak, AdamW with weight decay 0.01, weights after the last iteration, seeded `random`/`numpy`/`torch`); only
the model, the peak learning rate and the number of iterations differ (`code/models_segformer_deeplab.py`).

| Item | SegFormer | DeepLabV3+ |
|---|---|---|
| Implementation | segmentation_models_pytorch 0.5.0 `Segformer` | segmentation_models_pytorch 0.5.0 `DeepLabV3Plus` |
| Encoder | MiT-B2, ImageNet-pretrained (smp-hub `mit_b2.imagenet`) | MobileNetV2, ImageNet-pretrained |
| Parameters | 24.72 M | 4.38 M |
| Peak learning rate | 6e-5 | 3e-4 (as the U-Net) |
| Output stride | decoder output at 1/4 of the input (224 → 56×56, 256 channels) | same |
| Upsampling | segmentation head 1×1 conv → bilinear ×4 to the input size; loss and threshold on the full-resolution logits | same |
| Iterations | 6,000 (selected, see below) | 6,000 (selected, see below) |
| Seeds | 0 only (single seed) | 0 only (single seed) |
| Protocols run | HR-trained (all inputs of the main protocol at ×2 and ×3), bicubic-retrained ×3, SR-retrained ×3; six datasets, five folds | same |

**Selection of the number of iterations** (one decision per segmenter, made before any test fold was evaluated; rule fixed
in advance; records in `code/selection/`): Özgenel, training folds of test fold 0 only — folds 1–3 for training, fold 4
(600 images) for validation; criterion = IoU of the HR input on the validation fold (LR/SR inputs and the test fold were
not looked at); rule = take the setting with the highest validation IoU unless it exceeds the 3,000-iteration setting by
less than 1.0 point. SegFormer candidates (validation HR IoU, %): 3,000 it @ 6e-5 74.38; **6,000 it @ 6e-5 77.08**;
3,000 it @ 1.2e-4 75.17; 3,000 it @ 3e-4 75.84. DeepLabV3+ candidates: 3,000 it @ 3e-4 73.09; **6,000 it @ 3e-4 75.77**;
3,000 it @ 1e-3 73.00; 6,000 it @ 1e-3 73.34. A 3,000-iteration SegFormer trained on test fold 0 before the selection
served only to detect under-convergence and is not part of any result.

## Revision experiments (all with the HR-trained U-Net of seed 0 unless stated; no further training)
| Experiment | Setting |
|---|---|
| Repeated seeds (Table S29) | HR-trained, bicubic-retrained and SR-retrained U-Net at ×3 trained with seeds 1 and 2 on all five folds of the six datasets (same recipe as seed 0); results per seed in `results/per_image/revision/unet_seeds_1_2.csv` |
| ×4 (Table S15) | HR-trained U-Net with bicubic, unsharp (radius 4) and SwinIR-S (official ×4 weights) inputs; `hr_trained_unet_x4.csv` |
| Calibration (Table S28) | 15 equal-width probability bins over all pixels; per bin: pixel count, sum of predicted probability, number of crack pixels; probability = sigmoid of the mean of the two TTA logits; `calibration_bins.csv` |
| Spectrum matching (Table S30) | `code/spectrum_matching.py`: 48 radial bands, per image and RGB channel, amplitude only, DC unchanged, 8-bit rounding; four inputs per scale (bicubic, SwinIR-S, bicubic with SR amplitude, SR with bicubic amplitude); fold-level sums of I/U at threshold 0.5, TP and predicted pixels at thresholds 0.05–0.95 (step 0.05), ground-truth pixels, calibration bins; `spectrum_matching_*.csv` |
| Degradation sweep and unseen types (Table S35) | `code/degradations.py`; ×3; inputs bicubic, unsharp (radius 3), SwinIR-S original weights, SwinIR-S fine-tuned (the per-fold fine-tuned weights of the main text), and the augmentation-trained U-Net with bicubic input; random quantities seeded by the image name; `degradation_sweep.csv.gz` |
| False alarms on all crack-free tiles (Table S36) | `code/crackfree_tiles.py`: all 252×252 crack-free tiles of the 4×-downscaled Özgenel (2,754) and QRCD (709) photographs, evaluated with the HR-trained U-Net of the fold of their photograph; inputs HR, bicubic, unsharp, SwinIR-S, Real-ESRGAN at ×2 and ×3 (LR = bicubic downsampling of the tile); false alarm = at least one predicted component of ≥ 10 px; `crackfree_all_tiles.csv` |
| Model-level false-positive scan (Table S29c) | for every U-Net and SegFormer model trained on Özgenel or QRCD: share of its false-positive pixels that lie on crack-free tiles, under its own input; flag threshold 50% fixed before the scan; `crackfree_model_scan.csv` |
| Computational cost (Table 8) | `code/cost_benchmark.py`; one RTX 5090, fp32, batch 1, HR output 504×504; raw measurements in `code/cost/e4_cost_*.json` |
