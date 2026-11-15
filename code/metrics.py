"""Per-image segmentation, skeleton and width metrics used in the paper (clean re-implementation of the evaluation code).

All quantities are counts, so that dataset-level metrics are obtained by summing over images and dividing
(pixel IoU accumulated over all test images; skeleton recall = hit skeleton pixels / all skeleton pixels, ...).

Definitions
  prediction p  : probability map >= 0.5 (binary)
  ground truth g: mask > 127
  skeleton      : skimage.morphology.skeletonize
  local width   : 2*d - 1 at a skeleton pixel, d = Euclidean distance transform of the binary mask (HR pixels)
  skeleton recall (hit): ground-truth skeleton pixel inside the prediction dilated twice (cross structuring element,
                         i.e. L1 distance <= 2 px);  skeleton precision analogously with the roles exchanged
  width matching : for every ground-truth skeleton pixel the nearest predicted-skeleton pixel is taken; a match
                   requires Euclidean distance <= 2 px; width error = predicted local width at that pixel minus the
                   ground-truth local width.  MAE and bias are averaged over matched points only (conditional on
                   detection); the fraction of matched points is reported alongside.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

TOL = 2


def local_width(mask: np.ndarray):
    """skeleton (bool array) and local width 2d-1 at skeleton pixels (float array)."""
    sk = skeletonize(mask) if mask.any() else np.zeros_like(mask, dtype=bool)
    w = 2 * ndi.distance_transform_edt(mask)[sk] - 1
    return sk, w


def image_counts(prob: np.ndarray, gt_mask: np.ndarray, thr: float = 0.5) -> dict:
    """Counts for one image. prob in [0,1] (HR grid), gt_mask uint8 or bool."""
    g = gt_mask > 127 if gt_mask.dtype != bool else gt_mask
    p = prob >= thr
    out = dict(intersection_px=int((p & g).sum()), union_px=int((p | g).sum()), pred_px=int(p.sum()), gt_px=int(g.sum()))
    gsk, gw = local_width(g)
    psk, _ = local_width(p)
    near_p = ndi.binary_dilation(p, iterations=TOL) if p.any() else p
    near_g = ndi.binary_dilation(g, iterations=TOL) if g.any() else g
    out.update(gt_skeleton_px=int(gsk.sum()), gt_skeleton_hit_px=int((gsk & near_p).sum()),
               pred_skeleton_px=int(psk.sum()), pred_skeleton_hit_px=int((psk & near_g).sum()))
    gy, gx = np.nonzero(gsk)
    if len(gy) and psk.any():
        dtp = ndi.distance_transform_edt(p)
        d, (iy, ix) = ndi.distance_transform_edt(~psk, return_indices=True)
        m = d[gy, gx] <= TOL
        err = (2 * dtp[iy[gy, gx], ix[gy, gx]] - 1) - gw
        out.update(width_matched_pts=int(m.sum()), width_err_sum=float(err[m].sum()), width_abs_err_sum=float(np.abs(err[m]).sum()))
    else:
        out.update(width_matched_pts=0, width_err_sum=0.0, width_abs_err_sum=0.0)
    out['gt_median_width_px'] = float(np.median(gw)) if len(gw) else float('nan')
    return out


def aggregate(rows: list[dict]) -> dict:
    """Dataset-level metrics from a list of image_counts() dicts."""
    s = {k: sum(r[k] for r in rows) for k in rows[0] if k != 'gt_median_width_px'}
    return dict(iou=100 * s['intersection_px'] / max(s['union_px'], 1),
                skeleton_recall=100 * s['gt_skeleton_hit_px'] / max(s['gt_skeleton_px'], 1),
                skeleton_precision=100 * s['pred_skeleton_hit_px'] / max(s['pred_skeleton_px'], 1),
                width_bias=s['width_err_sum'] / max(s['width_matched_pts'], 1),
                width_mae=s['width_abs_err_sum'] / max(s['width_matched_pts'], 1),
                width_valid_fraction=100 * s['width_matched_pts'] / max(s['gt_skeleton_px'], 1))


if __name__ == '__main__':
    g = np.zeros((128, 128), bool); g[60:65, 10:118] = True
    r = image_counts(g.astype(np.float32), (g * 255).astype(np.uint8))
    a = aggregate([r])
    assert a['iou'] == 100 and abs(a['width_bias']) < 1e-9 and a['width_valid_fraction'] > 90, a
    print('metrics self-test ok', a)
