# SPDX-FileCopyrightText: © 2025 Forschungszentrum Jülich GmbH
# SPDX-License-Identifier: GPL-3.0-or-later

"""Geometric band matching: projective, affine, epipolar transforms."""

import copy
import numpy as np
import cv2
from skimage.transform import warp as skimage_warp

from match.epipolar import epipolar_warp
from match.utils import accurate_image_matcher, interpolation_flags_CV2, interpolation_flags_skimage
from SIFcam.io import PairIO


def match_bands(pair_data, sensor_params, flann, out_paths,
                output_mat_path=None, pairing_master_band='Rad757',
                iterative_epipolar=True, override_transform_type=None,
                keep_data_in_memory=False):
    """
    Align 757 and 760 bands via feature-based matching + warping.

    Returns: (pair_data, status, bounds_757, bounds_760, HtMat)
    """
    slave_band = 'Rad760' if pairing_master_band == 'Rad757' else 'Rad757'

    if pair_data[slave_band] is None or pair_data[pairing_master_band] is None:
        return pair_data, 1, None, None, None

    io = PairIO(pair_data, keep_data_in_memory)
    pair_data[slave_band] = io.load(slave_band, divide_by=1000)
    pair_data[pairing_master_band] = io.load(pairing_master_band, divide_by=1000)

    params = copy.deepcopy(sensor_params)
    original_type = params['pairing_transform_type']
    if original_type == 'epipolar' and iterative_epipolar:
        params['pairing_transform_type'] = 'projective'
    if override_transform_type is not None:
        params['pairing_transform_type'] = override_transform_type

    # First pass
    result = _single_match(pair_data, params, flann,
                           master_key=pairing_master_band, slave_key=slave_band)
    pair_data, bounds_master, bounds_slave, HtMat, status = result

    # Iterative epipolar: second pass with epipolar transform
    if original_type == 'epipolar' and status == 0 and iterative_epipolar \
            and override_transform_type is None:
        params['pairing_transform_type'] = 'epipolar'
        result = _single_match(pair_data, params, flann,
                               master_key=pairing_master_band, slave_key=slave_band)
        pair_data, bm2, bs2, HtMat, status = result
        bounds_master = _combine_bounds(bounds_master, bm2)
        bounds_slave = _combine_bounds(bounds_slave, bs2)

    if status != 0:
        return io.mark_failed('BAND_MATCHING', (slave_band, pairing_master_band)), status, None, None, None

    # Map master/slave bounds back to 757/760
    if pairing_master_band == 'Rad757':
        bounds_757, bounds_760 = bounds_master, bounds_slave
    else:
        bounds_757, bounds_760 = bounds_slave, bounds_master

    io.save_multi([
        (slave_band, pair_data[slave_band], out_paths[0]),
        (pairing_master_band, pair_data[pairing_master_band], out_paths[1]),
    ])
    pair_data = io.flush()

    if output_mat_path is not None:
        io.save('HtMat', HtMat, output_mat_path, save_with='npy')
        pair_data = io.flush()

    return pair_data, status, bounds_757, bounds_760, HtMat


def _single_match(pair_data, params, flann, master_key, slave_key):
    """One round of feature matching + warping (slave warped onto master frame)."""
    flann['ransac_residual_threshold'] = params['pairing_ransac_residual_threshold']

    HtMat, status = accurate_image_matcher(
        pair_data[slave_key].copy(), pair_data[master_key].copy(),
        #   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        #   slave first, master second → H maps slave→master
        flann, mask=None,
        min_samples=params['pairing_min_samples'],
        finetune_metric=params['pairing_finetune_metric'],
        interpolation_method=params['pairing_interpolation_method'],
        camera_matrix=params['KMat'],
        transform_type=params['pairing_transform_type'],
    )
    if status != 0:
        return pair_data, None, None, None, status

    pair_data[master_key], pair_data[slave_key], status, bounds_master, bounds_slave = \
        warp_pair(pair_data[master_key], pair_data[slave_key],
                  H=HtMat, transform_type=params['pairing_transform_type'],
                  interpolation_method=params['pairing_interpolation_method'])
    pair_data['HtMat'] = HtMat
    return pair_data, bounds_master, bounds_slave, HtMat, status


def warp_pair(Im_master, Im_slave, H, transform_type, interpolation_method, **kwargs):
    """Warp slave onto master frame. Returns (master, warped_slave, status, bounds_master, bounds_slave)."""
    status = 0
    bounds = None

    if transform_type in ('projective', 'affine', 'similarity', None):
        Im_slavewarped, bounds = warp(H, Im_slave, Im_master.shape, interpolation_method)
        yMin, yMax, xMin, xMax = bounds
        Im_mastercropped = Im_master[yMin:yMax, xMin:xMax]

    elif transform_type == 'piecewise_affine':
        try:
            Im_slavewarped = skimage_warp(Im_slave, H.inverse,
                                          order=interpolation_flags_skimage[interpolation_method],
                                          output_shape=(Im_master.shape[1], Im_master.shape[0]))
            Im_slavewarped[Im_slavewarped == 0] = np.nan
            Im_mastercropped = Im_master
        except Exception:
            return None, None, 1, None, None

    elif transform_type == 'epipolar':
        Im_mastercropped, Im_slavewarped, status = epipolar_warp(Im_master, Im_slave, **H)
        if status == 0 and Im_mastercropped.shape != Im_slavewarped.shape:
            bounds = _valid_bounds(Im_mastercropped)

    else:
        raise NotImplementedError(f'transform_type={transform_type}')

    return Im_mastercropped, Im_slavewarped, status, bounds, bounds


def warp(H, Im, shape, interpolation_method):
    """WarpPerspective + crop to valid region. Returns (cropped, bounds)."""
    H = np.asarray(H)
    corners = np.array([[0, shape[1], 0, shape[1]],
                        [0, 0, shape[0], shape[0]]],
                       dtype=np.float32).T.reshape(-1, 1, 2)

    transformed = cv2.perspectiveTransform(corners, H)
    registered = cv2.warpPerspective(
        Im, H, (shape[1], shape[0]),
        flags=interpolation_flags_CV2[interpolation_method],
        borderMode=cv2.BORDER_REPLICATE)

    x = np.clip(transformed[:, 0, 0], 0, shape[1] - 1)
    y = np.clip(transformed[:, 0, 1], 0, shape[0] - 1)

    xMin = int(np.ceil(max(x[0], x[2])))
    yMin = int(np.ceil(max(y[0], y[1])))
    xMax = int(np.floor(min(x[1], x[3])))
    yMax = int(np.floor(min(y[2], y[3])))

    return registered[yMin:yMax, xMin:xMax], (yMin, yMax, xMin, xMax)


def _valid_bounds(img):
    rows = np.any(img != 0, axis=1)
    cols = np.any(img != 0, axis=0)
    return (int(np.argmax(rows)), int(len(rows) - np.argmax(rows[::-1])),
            int(np.argmax(cols)), int(len(cols) - np.argmax(cols[::-1])))


def _combine_bounds(b1, b2):
    if b1 is None:
        return b2
    if b2 is None:
        return b1
    yMin1, yMax1, xMin1, xMax1 = b1
    yMin2, yMax2, xMin2, xMax2 = b2
    return (yMin1 + yMin2, yMin1 + yMax2, xMin1 + xMin2, xMin1 + xMax2)
