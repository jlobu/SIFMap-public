# SPDX-FileCopyrightText: © 2025 Forschungszentrum Jülich GmbH
# SPDX-License-Identifier: GPL-3.0-or-later

"""
PairingPipeline: orchestrates the full geometric alignment sequence.

Usage:
    pairing = PairingPipeline(pairing_params, flann, result_path, parallel_params)
    data, remove = pairing.run(data, ids, paths)
"""

import os
from functools import partial
from os.path import join as pjoin
import numpy as np

from data.utils import run_jobs, load_image, profile
from SIFcam.io import PairIO
from SIFcam.pairing.bands import match_bands
from SIFcam.pairing.optical_flow import refine_with_optical_flow
from SIFcam.pairing.motion_blur import model_SIFcam_motion_blur
from SIFcam.utils import pad_and_mask, apply_radiance_blur


class PairingPipeline:
    """
    Geometric alignment of 757/760 image pairs.

    Sequence:
      1. Band matching (projective / affine / epipolar / roma)
      2. Motion blur estimation (optional)
      3. Optical flow refinement (optional)
      4. Post-align: pad to original frame + apply masks
    """

    def __init__(self, pairing_params, flann, result_path, parallel_params,
                 pairing_master_band='Rad757', roma_config=None, stereo_config=None):

        self.depth_estimator = None
        if pairing_params.get('pairing_depth_estimation', False):
            stereo = stereo_config or {}
            self.depth_estimator = dict(
                K=np.asarray(pairing_params['KMat'], dtype=np.float64),
                baseline_m=float(stereo.get('baseline_m', 0.068)),
                R=None if stereo.get('R') is None else np.asarray(stereo['R'], dtype=np.float64),
            )

        self.pairing_params = pairing_params 
        self.flann = flann
        self.result_path = result_path
        self.parallel_params = parallel_params
        self.pairing_master_band = pairing_master_band
        self.roma_config = roma_config or {}
    
    @profile()
    def run(self, data, ids, get_paths_fn, parallel_context=None):
        """
        Execute the full pairing sequence on a list of pair_data dicts.

        Args:
            data: list of pair_data dicts (must contain Rad757/Rad760).
            ids: list of pair identifiers.
            get_paths_fn: callable(i) -> dict with 'rad', 'radnm', 'proj_mat', 'mb' keys.
            parallel_context: optional joblib context.

        Returns:
            data, remove, bounds_757, bounds_760, HtMat
        """
        transform_type = self.pairing_params['pairing_transform_type']
        use_roma = transform_type == 'roma'

        bounds_757 = [None] * len(data)
        bounds_760 = [None] * len(data)
        HtMat = [None] * len(data)

        #apply_radiance_blur(data, self.pairing_params.get('radiance_blur_config'))

        if use_roma:
            # change temporarily the transform_type
            saved_transform_type = 'roma'
            self.pairing_params['pairing_transform_type'] = 'projective'
            saved_flow = self.pairing_params.get('pairing_optical_flow_refinement')
            self.pairing_params['pairing_optical_flow_refinement'] = None

        if use_roma and not self.roma_config.get('on_matched', False):
            data, remove = self._run_roma(data, ids, get_paths_fn, 'radnm',
                                          parallel_context)
            return data, remove, bounds_757, bounds_760, HtMat

        # Geometric matching
        data, remove, bounds_757, bounds_760, HtMat = self._run_geometric(
            data, get_paths_fn, parallel_context)

        if use_roma and self.roma_config.get('on_matched', False):
            data, remove_roma, valid_paths_idx = self._run_roma(data, ids, get_paths_fn, 'rad',
                                                                parallel_context)
            # remove_roma: list of local indices into the filtered subset
            # Map back to global indices, union with geometric failures
            remove_set = {i for i, flag in enumerate(remove) if flag}
            remove_set.update(valid_paths_idx[j] for j in remove_roma)
            remove = tuple(i in remove_set for i in range(len(data)))

        if use_roma:
            # switch back temporarily overwritten fields
            self.pairing_params['pairing_transform_type'] = saved_transform_type
            self.pairing_params['pairing_optical_flow_refinement'] = saved_flow

        # Motion blur
        self._run_motion_blur(data, get_paths_fn, bounds_757, parallel_context)

        # Optical flow
        self._run_optical_flow(data, get_paths_fn, parallel_context)

        # Post-align
        self._run_post_align(data, get_paths_fn, bounds_757, bounds_760, parallel_context)

        return data, remove, bounds_757, bounds_760, HtMat

    def _run_geometric(self, data, get_paths_fn, parallel_context):
        jobs = []
        for i, pair_data in enumerate(data):
            paths = get_paths_fn(i)
            jobs.append(partial(
                match_bands, pair_data, self.pairing_params, self.flann,
                out_paths=paths['rad'],
                output_mat_path=paths['proj_mat'],
                pairing_master_band=self.pairing_master_band,
            ))

        results = run_jobs(jobs, **self.parallel_params, parallel_context=parallel_context)
        data = [r[0] for r in results]
        remove = tuple(r[1] != 0 for r in results)
        bounds_757 = tuple(r[2] for r in results)
        bounds_760 = tuple(r[3] for r in results)
        HtMat = tuple(r[4] for r in results)
        return data, remove, bounds_757, bounds_760, HtMat

    def _run_roma(self, data, ids, get_paths_fn, input_key, parallel_context):
        from roma.inference import iterate_dataset
        idx = [i for i in range(len(data))
               if os.path.exists(get_paths_fn(i)[input_key][0])]
        in_paths = [get_paths_fn(i)[input_key] for i in idx]
        out_paths = [get_paths_fn(i)['rad'] for i in idx]
        mb_paths = [get_paths_fn(i).get('mb') for i in idx]

        write_depth = self.pairing_params.get('pairing_depth_estimation', False)
        depth_paths = [get_paths_fn(i).get('depth') for i in idx] if write_depth else None
        proj_mat_paths = [get_paths_fn(i)['proj_mat'] for i in idx] if write_depth else None
        depth_estimator = self.depth_estimator if write_depth else None

        data, remove = iterate_dataset(
            in_paths, [ids[i] for i in idx],
            batch_size=16, out_paths=out_paths, mb_paths=mb_paths,
            depth_paths=depth_paths, proj_mat_paths=proj_mat_paths,
            depth_estimator=depth_estimator,
            data=data, pairing_master_band=self.pairing_master_band,
            clahe=self.pairing_params.get('roma_clahe', False),
            roma_config=self.roma_config,
        )

        valid_path_idx = idx
        return data, remove, valid_path_idx

    def _run_motion_blur(self, data, get_paths_fn, bounds_757, parallel_context):
        if not self.pairing_params.get('pairing_motion_blur_estimation'):
            return
        pad = self.pairing_params.get('pairing_pad_aligned_channels', False)
        jobs = []
        for i, pair_data in enumerate(data):
            if pair_data['Rad757'] is None:
                continue
            paths = get_paths_fn(i)
            jobs.append(partial(
                model_SIFcam_motion_blur, pair_data,
                bounds_757[i], paths['rad'][1], paths['mb'], pad,
            ))
        if jobs:
            list(run_jobs(jobs, **self.parallel_params, parallel_context=parallel_context))

    def _run_optical_flow(self, data, get_paths_fn, parallel_context):
        if not self.pairing_params.get('pairing_optical_flow_refinement'):
            return
        master = self.pairing_master_band
        slave_idx = 0 if master == 'Rad757' else 1
        jobs = []
        for i, pair_data in enumerate(data):
            if pair_data['Rad757'] is None:
                continue
            paths = get_paths_fn(i)
            jobs.append(partial(
                refine_with_optical_flow, pair_data, self.pairing_params,
                master=master, out_path=paths['rad'][slave_idx],
            ))
        if jobs:
            list(run_jobs(jobs, **self.parallel_params, parallel_context=parallel_context))

    def _run_post_align(self, data, get_paths_fn, bounds_757, bounds_760,
                        parallel_context):
        jobs = []
        valid_indices = []
        for i, pair_data in enumerate(data):
            if pair_data['Rad757'] is None:
                continue
            paths = get_paths_fn(i)
            raw_key = 'rawRad757'
            if isinstance(pair_data.get(raw_key), str) or pair_data[raw_key] is None:
                original_shape = load_image(paths['raw'][1], divide_by=None).shape
            else:
                original_shape = pair_data[raw_key].shape
            jobs.append(partial(
                pad_and_mask, pair_data, self.pairing_params,
                original_shape, bounds_757[i], bounds_760[i], paths,
            ))
            valid_indices.append(i)

        if not jobs:
            return
        results = list(run_jobs(jobs, **self.parallel_params,
                                parallel_context=parallel_context))
        for idx, result in zip(valid_indices, results):
            data[idx] = result
