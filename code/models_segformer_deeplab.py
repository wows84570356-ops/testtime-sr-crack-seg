"""Second and third segmenters (SegFormer MiT-B2; DeepLabV3+ MobileNetV2) and their fixed-in-advance selection rule.

Both models come from segmentation_models_pytorch (smp) 0.5.0 with ImageNet-pretrained encoders.  The training loop is
the one of train_unet.py line by line (random 224x224 crops, 90-degree rotations and horizontal flips, brightness jitter,
batch 16, BCE + soft Dice, fp16 autocast, 200-iteration warm-up then cosine decay to 5% of the peak, AdamW with weight
decay 0.01, weights after the last iteration, seeded random/numpy/torch); only the model and the peak learning rate and
number of iterations differ.  Both models predict at 1/4 of the input resolution; the logits are upsampled bilinearly to
the input size before the loss and before thresholding (see upsample_logits), as in inference.

Selection of the number of iterations (done once, before any test fold was evaluated; see code/selection/*.json):
  * data: Ozgenel, training folds of test fold 0 only -- folds 1-3 for training, fold 4 (600 images) for validation;
  * criterion: IoU of the HR input on the validation fold (LR and SR inputs and the test fold were never looked at);
  * rule (fixed in advance): take the setting with the highest validation IoU unless it exceeds the 3,000-iteration
    setting by less than 1.0 point, in which case keep 3,000 iterations;
  * the selected setting is then used for all datasets, folds and retrained models of that segmenter.
Result: SegFormer 6,000 iterations at peak lr 6e-5 (candidates in selection/segformer_select.json);
        DeepLabV3+ 6,000 iterations at peak lr 3e-4 (selection/dlv3mb2_select.json).
"""
import torch.nn.functional as F

PEAK_LR = {'segformer': 6e-5, 'dlv3mb2': 3e-4}
ITERS = {'segformer': 6000, 'dlv3mb2': 6000}


def make_model(model, pretrained=True):
    import segmentation_models_pytorch as smp
    w = 'imagenet' if pretrained else None
    if model == 'segformer':
        return smp.Segformer('mit_b2', encoder_weights=w, classes=1)
    if model == 'dlv3mb2':
        return smp.DeepLabV3Plus('mobilenet_v2', encoder_weights=w, classes=1)
    raise KeyError(model)


def upsample_logits(logits, size):
    """Bilinear upsampling of low-resolution logits to the input size (training loss and inference)."""
    if logits.shape[-2:] != tuple(size):
        logits = F.interpolate(logits, size=size, mode='bilinear', align_corners=False)
    return logits


def cosine_lr(it, iters, peak):
    """Learning-rate schedule shared with the U-Net: 200-iteration linear warm-up, cosine decay to 5% of the peak."""
    import math
    return peak * min(1.0, (it + 1) / 200) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * it / iters)))


if __name__ == '__main__':
    import torch
    for m in ('segformer', 'dlv3mb2'):
        net = make_model(m, pretrained=False)
        n = sum(p.numel() for p in net.parameters()) / 1e6
        y = upsample_logits(net(torch.zeros(1, 3, 224, 224)), (224, 224))
        print(f'{m}: {n:.2f} M parameters, output {tuple(y.shape)}')
