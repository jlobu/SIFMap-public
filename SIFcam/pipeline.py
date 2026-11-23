# SPDX-FileCopyrightText: © 2025 Forschungszentrum Jülich GmbH
# SPDX-FileContributor: Armagan Elibol
# SPDX-FileContributor: Christian Hirt
# SPDX-FileContributor: Jim Buffat <j.buffat@fz-juelich.de>
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
SIFcam processing orchestration — per-pair chain only.

Owns the *sequence* of SIFcam stages and implements no algorithm itself. Each
stage delegates to its owning module:

    SIFcam.data.SIFcam              radiance calibration, reflectance, SIF
    SIFcam.pairing.PairingPipeline  geometric band matching

Mandatory ordering (the reason this orchestrator exists):

    1. radiance calibration   (per-pair, independent)
    2. pairing                (aligns 757/760 — required before 3)
    3. reflectance + SIF      (FLD is a per-pixel difference of the ALIGNED bands)

SIF cannot be computed before pairing, so the radiometric class's two halves
are driven separately with pairing in between.

Global mapping (registration / alignment / visualization) is NOT here — it is a
different concern and lives in run_utils, which calls process_sifcam() for the
SIFcam stage.
"""

import os
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"   # must precede import cv2
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning,ignore::RuntimeWarning"

import json
from contextlib import nullcontext
from joblib import Parallel

from data.utils import init_with_valid_kwargs

# ─── RUN PRELUDE ─────────────────────────────────────────────────────────────

def prepare_numba_import(n_threads):
    n_threads = str(n_threads)
    for var in ("NUMBA_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[var] = n_threads
    os.environ["NUMBA_THREADING_LAYER"] = "omp"


def _prepare_run(parallel_params, params_to_log):
    """Configure numba threading once and echo the active configuration."""
    print('#' * 69)
    print('Preparing Run\n')

    prepare_numba_import(parallel_params['n_threads'])
    import numba
    numba.set_num_threads(parallel_params['n_threads'])
    print(f'Running with {numba.get_num_threads()} threads and threading '
          f'layer `{numba.config.THREADING_LAYER}`\n')

    for name, params in params_to_log.items():
        print(f'\n--------------------- \n{name} Parameters\n',
              json.dumps(params, indent=4), '\n---------------------\n')


def _parallel_context(parallel_params):
    """joblib Parallel context if process-parallel is requested, else nullcontext.

    Returns (context_manager, parallel_context_or_None) to be used as
    `with ctx: ... process_sifcam(..., parallel_context=pc)`.
    """
    use_ctx = (parallel_params.get('do_parallel')
               and not parallel_params.get('individual_worker_pools'))
    ctx = init_with_valid_kwargs(Parallel, **parallel_params) if use_ctx else nullcontext()
    return ctx, (ctx if use_ctx else None)


# ─── CORE ORCHESTRATION: calibrate → pair → reflectance/SIF ──────────────────

def process_sifcam(data_params, preproc_params, sensor_params, flann,
                   parallel_params, feature_params, roma_params,
                   compute_reflectance=True, compute_features=False,
                   parallel_context=None):
    from SIFcam.data import SIFcam
    from SIFcam.pairing import PairingPipeline
    from SIFcam.features import extract_features_parallel

    cam = SIFcam(**data_params, **preproc_params, **feature_params,
                 sensor_params=sensor_params, flann=flann,
                 parallel_params=parallel_params, roma_config=roma_params)

    load  = preproc_params.get('load_data', True)
    write = preproc_params.get('write', True)
    wnm = preproc_params.get('write_nonmatched', False)
    keep  = preproc_params.get('keep_data_in_memory', True)

    # 1. Radiance calibration
    # If we load but want the reflectance, skip.
    if not (load and compute_reflectance):
        cam.compute_radiance(load_data=load, write=write,
                             keep_data_in_memory=keep, 
                             write_nonmatched=wnm, 
                             parallel_context=parallel_context)

        # 2. Pairing — its own config, NOT the sensor dict.
        pairing_config = dict(preproc_params)
        pairing_config['KMat'] = cam.processing_params['KMat']   # geometric, lives in sensor file
        pairing_config['mask'] = cam.processing_params['mask']   # applied in post-align
        pairing_config['stereo'] = cam.processing_params['stereo']

        pairing = PairingPipeline(
            pairing_params=pairing_config,
            flann=flann,
            result_path=cam.result_path,
            parallel_params=cam.parallel_params,
            pairing_master_band=preproc_params.get('pairing_master_band', 'Rad757'),
            roma_config=roma_params,
            stereo_config=cam.processing_params['stereo']
        )
        cam._data, remove, *_ = pairing.run(
            cam._data, cam.ids, cam.get_paths, parallel_context=parallel_context)
        cam.remove(remove)

    # 3 + 4. Reflectance + SIF
    if compute_reflectance:
        cam.compute_reflectance_fluorescence(load_data=load, write=write,
                                             keep_data_in_memory=keep,
                                             write_nonmatched=wnm,
                                             parallel_context=parallel_context)

    # 5. SIFT features for downstream global registration (per-pair, last SIFcam stage)
    if compute_features:
        cam._data, remove = extract_features_parallel(
            cam._data, cam.paths, cam.result_path, cam.parallel_params,
            parallel_context=parallel_context,
            load=preproc_params.get('load_features', True),
            write=write,
            keep_data_in_memory=keep,
            **feature_params)
        cam.remove(remove)

    return cam

# ─── SIFCAM-ONLY ENTRY POINTS ────────────────────────────────────────────────

def run_preprocessing(data_params, preproc_params, sensor_params, flann,
                      parallel_params, feature_params, roma_params, **kwargs):
    """Radiance + pairing + reflectance + SIF. No mapping."""
    _prepare_run(parallel_params, dict(
        Data=data_params, Sensor=sensor_params, Preprocessing=preproc_params))
    print('#' * 69)
    print('SIF image generation: calibrate → pair → reflectance → SIF\n')

    ctx, pc = _parallel_context(parallel_params)
    with ctx:
        process_sifcam(data_params, preproc_params, sensor_params, flann,
                       parallel_params, feature_params, roma_params,
                       compute_reflectance=True, parallel_context=pc)


def run_radiance_preprocessing(data_params, preproc_params, sensor_params, flann,
                               parallel_params, feature_params, roma_params, **kwargs):
    """Radiance calibration + pairing only. For reading reflectance-panel values."""
    _prepare_run(parallel_params, dict(
        Data=data_params, Sensor=sensor_params, Preprocessing=preproc_params))
    print('#' * 69)
    print('Radiance preprocessing: calibrating and registering C757-C760 pairs\n')

    ctx, pc = _parallel_context(parallel_params)
    with ctx:
        process_sifcam(data_params, preproc_params, sensor_params, flann,
                       parallel_params, feature_params, roma_params,
                       compute_reflectance=False, parallel_context=pc)
