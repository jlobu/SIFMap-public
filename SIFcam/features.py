# SPDX-FileCopyrightText: © 2025 Forschungszentrum Jülich GmbH
# SPDX-License-Identifier: GPL-3.0-or-later

"""SIFT feature extraction for downstream registration."""

import os
import numpy as np
from functools import partial
from os.path import join as pjoin

from match.utils import run_SIFT
from data.utils import run_jobs, load_image
from SIFcam.io import PairIO
from SIFcam.utils import def_to_mask


def ensure_features_in_memory(data):
    """
    Reload feature arrays from their saved .npy paths if the dict currently
    holds path strings (keep_data_in_memory=False). No-op if already arrays.

    Registration (match.register) indexes features as arrays, so they must be
    in memory before register_images runs.
    """
    for pair_data in data:
        for key in ('features', 'points', 'valid_points'):
            val = pair_data.get(key)
            if isinstance(val, str):
                pair_data[key] = load_image(val)
    return data


def extract_features(pair_data, thres, load, write, keep_data_in_memory,
                     out_dir, file_name, n_SIFT_features=10000,
                     feature_prod='Rad757', feature_mask=None):
    io = PairIO(pair_data, keep_data_in_memory)
    stem = pair_data['id']
    points_path = pjoin(out_dir, 'FEATURE_FILES', f'{stem}_points.npy')
    features_path = pjoin(out_dir, 'FEATURE_FILES', f'{stem}_features.npy')

    if not load:
        if pair_data[feature_prod] is None:
            return io.mark_failed('NO FLUORESCENCE DETECTED'), True

        fprod = io.load(feature_prod).copy()   # writable copy: run_SIFT mutates in place
        if feature_mask is not None:
            fprod[def_to_mask(fprod, feature_mask)] = np.nan

        features, valid_points, status = run_SIFT(fprod, n_SIFT_features)
        if features is None or status > 0 or len(features) <= thres:
            io.flush()
            return io.mark_failed('SIFT: NOT ENOUGH FEATURES DETECTED'), True

        pair_data['points'] = pair_data['valid_points'] = valid_points
        pair_data['features'] = features

        if write or not keep_data_in_memory:
            io.save('points', valid_points, points_path, save_with='npy')
            io.save('features', features, features_path, save_with='npy')
            pair_data = io.flush()
        return pair_data, False

    if load and not os.path.exists(points_path):
        print(f'Loading features failed for {os.path.basename(file_name)}: '
              f'missing {points_path}')
        return pair_data, True

    pair_data['points'] = pair_data['valid_points'] = load_image(points_path)
    pair_data['features'] = load_image(features_path)
    return pair_data, False


def extract_features_parallel(data, paths, result_path, parallel_params,
                              parallel_context=None,
                              load=True, write=True, keep_data_in_memory=False,
                              **feature_params):
    """
    Run extract_features over all pairs, returning (data, remove).

    load / write / keep_data_in_memory are explicit (not buried in
    feature_params) so process_sifcam can pass them as named args without
    them silently shadowing the real feature_params keys.

    feature_params carries: n_SIFT_features_per_image, n_features_threshold,
    feature_product, feature_mask (the latter already renamed from `mask`
    by read_params).
    """
    n_SIFT_features = feature_params.get('n_SIFT_features_per_image', 10000)
    thres           = feature_params.get('n_features_threshold', 100)
    feature_prod    = feature_params.get('feature_product', 'Rad757')
    feature_mask    = feature_params.get('feature_mask')

    jobs = []
    for i, pair_data in enumerate(data):
        jobs.append(partial(
            extract_features,
            pair_data,
            thres=thres,
            load=load,
            write=write,
            keep_data_in_memory=keep_data_in_memory,
            out_dir=result_path,
            file_name=os.path.basename(paths[i][0]),
            n_SIFT_features=n_SIFT_features,
            feature_prod=feature_prod,
            feature_mask=feature_mask,
        ))

    save_data, remove = zip(*run_jobs(jobs, **parallel_params,
                                      parallel_context=parallel_context))
    return save_data, remove
