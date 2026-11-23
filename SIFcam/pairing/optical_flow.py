# SPDX-FileCopyrightText: © 2025 Forschungszentrum Jülich GmbH
# SPDX-License-Identifier: GPL-3.0-or-later

"""Farneback optical flow refinement of the slave band after geometric matching."""

import numpy as np
import cv2

from match.utils import interpolation_flags_CV2
from SIFcam.io import PairIO


def refine_with_optical_flow(pair_data, sensor_params, master='Rad757',
                             out_path=None, keep_data_in_memory=False):
    """Align the slave band to the master via dense optical flow."""
    method = sensor_params.get('pairing_optical_flow_refinement')
    if method is None:
        return pair_data

    io = PairIO(pair_data, keep_data_in_memory)
    slave = 'Rad760' if master == 'Rad757' else 'Rad757'
    pair_data[master] = io.load(master, divide_by=1000)
    pair_data[slave] = io.load(slave, divide_by=1000)

    if method == 'farneback':
        flow = _farneback(_normalize(pair_data[master]), _normalize(pair_data[slave]))
    else:
        raise NotImplementedError(f'Unknown optical flow method: {method}')

    pair_data[slave] = _apply_flow(
        pair_data[slave], flow,
        interpolation_flags_CV2[sensor_params['pairing_interpolation_method']])

    if out_path is not None:
        io.save(slave, pair_data[slave], out_path)
        pair_data = io.flush()
    return pair_data


def _normalize(a):
    """Scale to [0, 255] uint8-equivalent float, NaN → 0 (input for CLAHE)."""
    g = (a - np.nanmin(a)) / (np.nanmax(a) - np.nanmin(a)) * 255
    g[np.isnan(g)] = 0
    return g


def _farneback(image1, image2):
    return cv2.calcOpticalFlowFarneback(
        _clahe(image1), _clahe(image2), None,
        pyr_scale=0.5, levels=20, winsize=6, iterations=300,
        poly_n=6, poly_sigma=0.4, flags=0)


def _clahe(img):
    minv, scale = np.nanmin(img), np.nanmax(img) - np.nanmin(img)
    img8 = ((img - minv) / scale * 255).astype(np.uint8)
    return cv2.createCLAHE(clipLimit=5, tileGridSize=(32, 32)).apply(img8).astype(np.float32)


def _apply_flow(arr, flow, interpolation_flag):
    h, w = arr.shape
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (xx - flow[:, :, 0]).astype(np.float32)
    map_y = (yy - flow[:, :, 1]).astype(np.float32)
    return cv2.remap(arr, map_x, map_y, interpolation_flag)
