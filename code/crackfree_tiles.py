"""False alarms on all crack-free tiles (Supplementary Table S36): tiling rule and false-alarm definition.

The main protocol (prepare_data.py) cuts the 4x-downscaled Ozgenel and QRCD photographs into 252x252 tiles, keeps every
tile with at least 20 crack pixels and a random 15% of the crack-free tiles.  For Table S36 the remaining crack-free tiles
were cut from the same photographs with the same procedure (crack_free_tiles_of_photo below) and evaluated with the
HR-trained U-Net of the fold that holds the photograph, so that no tile is seen by the model that evaluates it.

For every tile and input (HR, bicubic/unsharp/SwinIR-S/Real-ESRGAN at x2 and x3; the LR image is the HR tile bicubically
downsampled, exactly as in the main protocol) the binarised prediction (threshold 0.5) is labelled into connected
components (8-connectivity, scipy.ndimage.label) and the tile counts as a false alarm when at least one component has at
least 10 pixels (is_false_alarm).  The per-tile outputs are released in results/per_image/revision/crackfree_all_tiles.csv
(columns pred_px and pred_components_ge10px).
"""
import numpy as np

TILE = 252
MIN_CRACK_PX = 20
MIN_COMPONENT_PX = 10


def crack_free_tiles_of_photo(image_4x, mask_4x):
    """Yield (y, x, tile_image, tile_mask) for every grid tile of a 4x-downscaled photograph whose mask is empty.
    image_4x: uint8 RGB after area downscaling by 4; mask_4x: uint8 {0, 255} after area downscaling and thresholding
    at 0.5 (as in prepare_data.py).  The grid starts at (0, 0) with a stride of TILE; partial tiles at the border are
    dropped, as in the main protocol."""
    h, w = mask_4x.shape
    for y in range(0, h - TILE + 1, TILE):
        for x in range(0, w - TILE + 1, TILE):
            m = mask_4x[y:y + TILE, x:x + TILE]
            if (m > 0).sum() == 0:
                yield y, x, image_4x[y:y + TILE, x:x + TILE], m


def components_ge(pred_mask, min_px=MIN_COMPONENT_PX):
    """Number of connected components (8-connectivity) of a binary prediction with at least min_px pixels."""
    from scipy import ndimage as ndi
    lab, n = ndi.label(pred_mask, structure=np.ones((3, 3), int))
    if n == 0:
        return 0
    return int((np.bincount(lab.ravel())[1:] >= min_px).sum())


def is_false_alarm(pred_mask):
    return components_ge(pred_mask) >= 1


def false_alarm_rate(n_components_per_tile):
    """Share (%) of tiles with at least one component of >= 10 px; input: 1-D array of per-tile component counts."""
    c = np.asarray(n_components_per_tile)
    return float((c >= 1).mean() * 100)


def photo_bootstrap_interval(flags, groups, n_resamples=2000, seed=0):
    """95% percentile interval of the false-alarm rate with source photographs as the resampling unit."""
    flags = np.asarray(flags, bool)
    ug, inv = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(inv)
    bd = np.searchsorted(inv[order], np.arange(len(ug) + 1))
    idx = [order[bd[g]:bd[g + 1]] for g in range(len(ug))]
    rng = np.random.default_rng(seed)
    bs = np.empty(n_resamples)
    for k in range(n_resamples):
        pick = np.concatenate([idx[g] for g in rng.integers(0, len(ug), len(ug))])
        bs[k] = flags[pick].mean() * 100
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(lo), float(hi)


if __name__ == '__main__':
    p = np.zeros((40, 40), bool)
    p[5:8, 5:8] = True
    assert not is_false_alarm(p)
    p[20:25, 20:22] = True
    assert is_false_alarm(p)
    print('self-test ok')
