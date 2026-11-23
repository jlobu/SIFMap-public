# SPDX-FileCopyrightText: © 2025 Forschungszentrum Jülich GmbH
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Mask and padding primitives shared by radiometric and geometric stages.

Keeping these in one place guarantees a mask is defined exactly once
and translated between frames consistently.
"""

import numpy as np
import cv2
import numpy as np
import scipy.ndimage as ndimage
import os

from SIFcam.io import PairIO


def def_to_mask(arr, mask_def):
    """Translate a mask definition into a bool array (True = masked).

    Supported definitions: point_mask (circular regions) and threshold_mask.
    Does not modify arr.
    """
    out = np.zeros(arr.shape, dtype=bool)
    if mask_def is None:
        return out

    pm = mask_def.get('point_mask')
    if pm is not None:
        b = pm['buffer']
        for (x, y) in pm['locs']:
            out[x - b // 2:x + b // 2, y - b // 2:y + b // 2] = True

    th = mask_def.get('threshold_mask')
    if th is not None:
        if 'upper_th' in th:
            out |= arr > th['upper_th']
        if 'lower_th' in th:
            out |= arr < th['lower_th']
    return out


def mask_to_frame(mask_def, bounds):
    """Express point_mask locations relative to a crop origin (yMin, xMin).

    threshold_mask is value-based and therefore frame-independent.
    """
    if mask_def is None:
        return None
    if bounds is None or mask_def.get('point_mask') is None:
        return mask_def
    yMin, _, xMin, _ = bounds
    pm = mask_def['point_mask']
    shifted = dict(pm)
    shifted['locs'] = [(x - xMin, y - yMin) for (x, y) in pm['locs']]
    return {**mask_def, 'point_mask': shifted}


def pad_to_original(img, original_shape, bounds):
    """Place a cropped array back into the original frame, NaN-filling the border.

    Pads the trailing two (spatial) axes only, so it works for 2D radiance and
    channel-first maps such as the (2, h, w) motion-blur map. No-op when shapes
    already match or there are no bounds.
    """
    if bounds is None or img.shape[-2:] == tuple(original_shape):
        return img
    yMin, _, xMin, _ = bounds
    H, W = original_shape
    h, w = img.shape[-2:]
    yMax, xMax = min(yMin + h, H), min(xMin + w, W)

    pad_shape = (H, W) if img.ndim == 2 else img.shape[:-2] + (H, W)
    padded = np.full(pad_shape, np.nan, dtype=img.dtype)

    dy, dx = yMax - yMin, xMax - xMin
    if img.ndim == 2:
        padded[yMin:yMax, xMin:xMax] = img[:dy, :dx]
    else:
        padded[..., yMin:yMax, xMin:xMax] = img[..., :dy, :dx]
    return padded


def pad_and_mask(pair_data, sensor_params, original_shape,
                 bounds_757, bounds_760, paths, keep_data_in_memory=False):
    """
    Place each aligned band back into the original frame (NaN-filled border)
    and apply the sensor exclusion mask, expressed in the correct frame.
    """
    io = PairIO(pair_data, keep_data_in_memory)
    pad = sensor_params.get('pairing_pad_aligned_channels', False)
    mask = sensor_params.get('mask')

    def _compute(pd):
        configs = [('757', 'Rad757', bounds_757),
                   ('760', 'Rad760', bounds_760)]

        if 'Depth' in pd and pd['Depth'] is not None:
            configs.append(('757', 'Depth', bounds_757))

        for band, key, bounds in configs:
            img = pd[key]
            if img is None:
                continue

            mdef = mask.get(band) if mask is not None else None

            if pad and bounds is not None and img.shape != original_shape:
                img = pad_to_original(img, original_shape, bounds)
                mdef_use = mdef
            else:
                mdef_use = mask_to_frame(mdef, bounds)

            invalid = np.isnan(img)
            if mdef_use is not None:
                invalid |= def_to_mask(img, mdef_use)
            if invalid.any():
                img = img.copy()
                img[invalid] = np.nan
            pd[key] = img
        return pd

    outputs = [('Rad760', paths['rad'][0]), ('Rad757', paths['rad'][1])]

    if paths['depth'] is not None and os.path.exists(paths['depth']):
        outputs.append(('Depth', paths['depth']))

    return io.run_stage(outputs, outputs, _compute, load=False, write=True)


def apply_radiance_blur(pair_data, blur_config):
    """
    Blur Rad757/Rad760 per band according to blur_config. Mutates pair_data.

    blur_config: {band: {'method': 'gaussian'|'bilateral', ...}} or None.
      gaussian:  {'method': 'gaussian', 'sigma': <float>}
      bilateral: {'method': 'bilateral', 'd': int, 'sigmaColor': float,
                  'sigmaSpace': float, 'borderType': int}
    """
    if not blur_config:
        return pair_data

    for band, key in (('757', 'Rad757'), ('760', 'Rad760')):
        cfg = blur_config.get(band)
        if not cfg or cfg.get('method') is None:
            continue

        img = pair_data[key]
        mask = np.isnan(img)
        method = cfg['method']

        if method == 'gaussian':
            sigma = cfg.get('sigma', 1.0)
            if sigma <= 0:
                continue
            blurred = ndimage.gaussian_filter(img.astype(np.float32), sigma)
        elif method == 'bilateral':
            blurred = cv2.bilateralFilter(
                img.astype(np.float32),
                d=cfg.get('d', 6),
                sigmaColor=cfg.get('sigmaColor', 5),
                sigmaSpace=cfg.get('sigmaSpace', 1),
                borderType=cfg.get('borderType', cv2.BORDER_REFLECT))
        else:
            raise NotImplementedError(
                f"Blur method '{method}' not implemented. Use 'gaussian' or 'bilateral'.")

        blurred[mask] = np.nan
        pair_data[key] = blurred

    return pair_data
