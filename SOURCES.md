# Sources, versions and third-party components

## Datasets (all public; downloaded 2026-09-28 unless stated)

| Dataset | Source | Files used | Expected folder under `--root` for `prepare_data.py` |
|---|---|---|---|
| Özgenel | Mendeley Data, "Concrete crack segmentation dataset", V1, doi 10.17632/jwsn7tfbrp.1 (single `.rar`, 746 MB) | `rgb/` 458 photographs 4032×3024, `BW/` masks | `concreteCrackSegmentationDataset/{rgb,BW}` |
| YCD | Google-Drive link in the CrackSeg-GWD README (github.com/mohammedameen426/CrackSeg-GWD); `YCD.zip` 33 MB | train 623 + test 155 images | `YCD/YCD_crack_dataset/{train/image,train/label,test/test_img,test/test_lab}` |
| SteelCrack | github.com/hzlbbfrog/Civil-dataset → Google Drive, `SteelCrack.zip` 936 MB | Train 3,300 / Validation 525 / Test 530 (512²) | `SteelCrack/{Train,Validation,Test}/{images,masks}` |
| Crack500 | authors' "pavement crack datasets" archive (F. Yang et al.), `pavement_crack_datasets.zip` | official 640×360 crops `traincrop/valcrop/testcrop` (3,368 files, 4 duplicate names → 3,364) | `pavement_fyang/pavement crack datasets/CRACK500/{traincrop,valcrop,testcrop}` |
| DeepCrack | official GitHub release `DeepCrack.zip` | `train_img/train_lab` + `test_img/test_lab` (537 → 527 after removing 10 duplicated names) | `DeepCrack/{train_img,train_lab,test_img,test_lab}` |
| QRCD | Google-Drive link in the CrackSeg-GWD README, `QRCD.zip` 366 MB | `train/image` 129 photographs 3024² (128 readable), `train/label` | `QRCD/Qingyuan_Road dataset (QRCD)/train/{image,label}` |

Preprocessing rules are documented in `code/prepare_data.py`; the resulting fold assignment is in `folds/`.

## Super-resolution models (official, unchanged weights)

| Model | Repository / release | Checkpoint file | SHA-256 (first 16 hex) | Inference |
|---|---|---|---|---|
| SwinIR-S (lightweight) ×2 | github.com/JingyunLiang/SwinIR, release v0.0 | `002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth` | 193b229909ca89cd | official `network_swinir.py`, `params` key; window 8, embed 60, depths [6,6,6,6]; whole image, reflect-pad to a multiple of 8 |
| SwinIR-S ×3 | same | `002_lightweightSR_DIV2K_s64w8_SwinIR-S_x3.pth` | 53af0cf0b1587675 | same |
| DMNet ×2 / ×3 | github.com/PRIS-CV/DMNet, commit e23b6a9 (2025-08-10) (`experiments/DMNetx2`, `DMNetx3`, `net_g_latest.pth`, `params_ema`) | `net_g_latest.pth` (4,883,695 B for ×2; 4,946,971 B for ×3) | 405fe257f1523d4e (×2), 95e499c38c8bed4a (×3) | official `basicsr/archs/dmnet_arch.py` with the official `options/test_DMNetx{2,3}.yml` settings (dim 48, groups 3, blocks 3, window 7, 6 heads); batch 1 (TLC); input reflect-padded to a multiple of 8; requires `cupy` |
| Real-ESRGAN ×2 | github.com/xinntao/Real-ESRGAN releases | `RealESRGAN_x2plus.pth` | 49fafd45f8fd7aa8 | official RRDBNet; ×3 obtained with `RealESRGAN_x4plus.pth` (SHA-256 4fa0d38905f75ac0) followed by Lanczos resizing to the ×3 size |

Fine-tuning of the two non-blind models on degraded pairs (Section IV-C of the paper): per scale factor and per test fold,
5,000 iterations on degraded-LR/HR pairs from the four training folds of all six datasets (192×192 HR patches, batch 4,
D4 augmentation), AdamW (lr 1e-4 → 1e-6 cosine, betas 0.9/0.99, no weight decay), loss L1 + 0.1·L1 on the FFT
coefficients, EMA 0.999, fp32; the degradation of the training pairs is the same blur-noise-JPEG model as the test images
(noise redrawn per patch). Fine-tuned weights are not redistributed (derivatives of third-party weights); the fine-tuning
procedure is described here and can be reproduced with the official model code.

## Software

| Component | Version |
|---|---|
| Python (U-Net training/inference, SwinIR-S, Real-ESRGAN) | 3.11.13; torch 2.9.1+cu128, torchvision 0.24.1+cu128, numpy 2.2.6, scipy 1.16.2, scikit-image 0.25.2, opencv-python 4.12.0, Pillow 11.3.0 |
| Python (DMNet inference) | 3.9.25; torch 2.8.0+cu128, torchvision 0.23.0+cu128, cupy 13.6.0, numpy 1.26.3 |
| GPU | one NVIDIA GeForce RTX 5090 (CUDA 12.8), Windows 11 |
| Statistics / audit scripts | numpy, scipy (as above) |

## What is computed where
* `prepare_data.py` → HR/mask/LR/degraded-LR images and `meta.json` (= `folds/*.csv`)
* official SR code → `<DS>/<method>_x<s>/*.png` for every LR and degraded-LR image
* `train_unet.py` → one checkpoint per (dataset, protocol, fold, seed)
* `infer_eval.py` + `metrics.py` → `results/per_image/*.csv`
* `stats.py` → paired differences, bootstrap intervals, p-values, Holm, TOST (Tables 3–4 and the supplementary tables)

## Additional software used in the revision
| Component | Version |
|---|---|
| segmentation_models_pytorch (SegFormer, DeepLabV3+) | 0.5.0 (installed with `--no-deps`; torch/timm unchanged) |
| huggingface_hub (encoder weights of segmentation_models_pytorch) | 1.0.0 |
| timm | 1.0.3 |
| opencv-python (degradations of Table S35) | 4.12.0 |

## Notes on third-party SR code
* SwinIR-S: the official repository was used from a local copy; the commit was not recorded. The checkpoint files and
  their SHA-256 prefixes above identify the weights.
* DMNet: model code and official weights were taken from `https://github.com/PRIS-CV/DMNet` at commit
  `e23b6a97b4801b50c272abe0c768c6fafd213fb3` (2025-08-10).
* Real-ESRGAN: official release weights; the RRDBNet architecture was re-implemented following `basicsr` and the weights
  were loaded strictly; inference in fp16 as in the official script; ×3 = ×4 model followed by Lanczos resizing.
* Fine-tuned SR weights are not redistributed (derivatives of third-party weights); the procedure is in SETTINGS.md.
