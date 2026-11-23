# SPDX-FileCopyrightText: © 2025 Forschungszentrum Jülich GmbH
# SPDX-FileContributor: Armagan Elibol
# SPDX-FileContributor: Christian Hirt
# SPDX-FileContributor: Jim Buffat <j.buffat@fz-juelich.de>
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
SIFMap run entry points and configuration parsing.

run() drives the GLOBAL MAPPING chain (registration → alignment → visualization)
on top of the SIFcam products. The SIFcam per-pair stage (calibrate → pair →
reflectance → SIF) is delegated to SIFcam.pipeline.process_sifcam: mapping lives
here, SIFcam processing lives there.

This module also owns the generic run-prelude helpers (numba threading setup,
config echo, joblib parallel-context factory) that BOTH the mapping run() and
SIFcam.pipeline import — they are not SIFcam-specific, so they live at the
lower layer and SIFcam.pipeline imports them from here.
"""

import os
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"   # must precede import cv2
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning,ignore::RuntimeWarning"

import os.path
import glob
import json
from os.path import join as pjoin
import yaml
import numpy as np

import warnings
from scipy.optimize import OptimizeWarning
from rasterio.errors import NotGeoreferencedWarning

warnings.filterwarnings("ignore", message=".*low contrast image.*")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
warnings.filterwarnings("ignore", category=OptimizeWarning,
                        message="Covariance of the parameters could not be estimated")
warnings.filterwarnings("ignore", message="No inliers found.",
                        category=UserWarning, module=r"skimage\.measure\.fit")
warnings.filterwarnings("ignore", message="invalid value encountered in cast",
                        category=RuntimeWarning)
warnings.filterwarnings("ignore", message="Dataset has no geotransform",
                        category=NotGeoreferencedWarning)


# ─── TRANSFORM FUNCTIONS ─────────────────────────────────────────────────────

def _transform_feature_params(section):
    params = get_from_dict(section, _PARAM_SCHEMA["feature_params"]["required"])
    if "mask" in params:
        params["feature_mask"] = params.pop("mask")
    return params


def _transform_parallel_params(section):
    params = get_from_dict(
        section, _PARAM_SCHEMA["parallel_params"]["required"]
    )
    if params.get("n_processes") is not None:
        params["n_jobs"] = params["n_processes"]
    else:
        params["n_jobs"] = os.cpu_count()

    if params.get("n_threads") is not None:
        params["n_threads"] = params["n_threads"]
    else:
        params["n_threads"] = os.cpu_count()

    params.update(prefer="processes", individual_worker_pools=False)
    return params


def _transform_flann_params(section):
    index_params = get_from_dict(section, ("algorithm", "trees"))
    search_params = get_from_dict(section, ("checks",))
    return dict(type=section["type"], args=(index_params, search_params))


def _transform_roma_params(section):
    if section is None:
        return {}
    if section.get("ckpt"):
        ckpt_hparams = load_hparams_from_ckpt(section["ckpt"])
        return {**ckpt_hparams, **section}
    return dict(section)



# ─── PARAM SCHEMA REGISTRY ───────────────────────────────────────────────────
# Each entry: config_section → (output_key, required_keys, transform_fn | None)
#
# transform_fn signature: (raw_section_dict) → output_dict
#   If None, a plain get_from_dict(section, required_keys) is used.

_PARAM_SCHEMA = {
    "data_params": dict(
        out_key="data_params",
        required=("dataset_path", "result_path", "camera_regex", "datatake_regex"),
    ),
    "preprocessing_params": dict(
        out_key="preproc_params",
        required=(
            "load_data", "load_features", "write", "keep_data_in_memory",
            "pairing_ransac_residual_threshold",
            "pairing_interpolation_method", "pairing_min_samples",
            "pairing_transform_type", "pairing_finetune_metric",
            "pairing_master_band", "pairing_optical_flow_refinement",
            "radiance_gaussian_blur", "sif_computation_method",
            "radiance_blur_config", "pairing_motion_blur_estimation",
            "pairing_pad_aligned_channels", "pairing_depth_estimation",
            "write_nonmatched",
        ),
    ),
    "registration_params": dict(
        out_key="register_params",
        required=(
            "load", "write", "min_n_correspondences",
            "ransac_residual_threshold", "n_features_trial",
            "min_movement", "protect_correspondences_in_close_images",
            "close_images_limit", "spread_points",
        ),
    ),
    "alignment_params": dict(
        out_key="align_params",
        required=(
            "load", "write", "optim_params",
            "n_outlier_removal", "manual_outlier_mode",
            "n_points", "outlier_threshold",
            "resume_optimization", "remove_disconnected_threshold",
        ),
    ),
    "vis_params": dict(
        out_key="visualization_params",
        required=(
            "mosaic_resolution", "mosaic_origin", "interpolation_method",
            "run", "n_processes", "products", "aggregation_methods",
        ),
    ),
    "feature_params": dict(
        out_key="feature_params",
        required=("n_SIFT_features_per_image", "n_features_threshold",
                  "feature_product", "mask"),
        transform=_transform_feature_params,
    ),
    "parallel_params": dict(
        out_key="parallel_params",
        required=("do_parallel", "n_processes", "n_threads"),
        transform=_transform_parallel_params,
    ),
    "flann_params": dict(
        out_key="flann",
        required=None,  # custom transform only
        transform=_transform_flann_params,
    ),
    "roma_params": dict(
        out_key="roma_params",
        required=None,
        transform=_transform_roma_params,
    ),
    # sensor_calibration_config is handled specially (path resolution)
}


# ─── MAIN PARSER ─────────────────────────────────────────────────────────────

def read_params(config_file, need_all=False):
    """Parse a YAML config file into the canonical parameter dict.

    Sections are driven by ``_PARAM_SCHEMA``.  Adding a new section or
    parameter only requires updating that registry (and the YAML file).
    """
    with open(config_file, "r") as fh:
        config = yaml.safe_load(fh)

    out = {}

    for section_name, spec in _PARAM_SCHEMA.items():
        section = config.get(section_name)
        if section is None:
            out[spec["out_key"]] = {}
            continue

        transform = spec.get("transform")
        if transform is not None:
            out[spec["out_key"]] = transform(section)
        else:
            required = spec["required"]
            if required is None:
                out[spec["out_key"]] = dict(section)
            else:
                out[spec["out_key"]] = get_from_dict(section, required, need_all)

    # ── sensor_calibration_config: special path-resolution logic ──
    if "sensor_calibration_config" in config:
        path = config["sensor_calibration_config"]
        if not os.path.isabs(path):
            path = os.path.join(os.path.dirname(config_file), path)
        out["sensor_params"] = dict(sensor_calibration_config=path)
    else:
        out["sensor_params"] = {}

    return out


# ─── RUN PRELUDE HELPERS ─────────────────────────────────────────────────────

def prepare_numba_import(n_threads):
    n_threads = str(n_threads)
    for var in ("NUMBA_NUM_THREADS",
                "MKL_NUM_THREADS",
                #"OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS"):
        os.environ[var] = n_threads

    os.environ["NUMBA_THREADING_LAYER"] = "omp"


def _prepare_run(parallel_params, params_to_log):
    """Configure numba threading once and echo the active configuration.

    params_to_log: ordered dict of {section_name: params_dict} to print.
    """
    print("#####################################################################")
    print("Preparing Run \n")

    prepare_numba_import(parallel_params['n_threads'])
    import numba
    numba.set_num_threads(parallel_params['n_threads'])
    print('Running with', numba.get_num_threads(),
          f'threads and threading layer `{numba.config.THREADING_LAYER}` ')

    for name, params in params_to_log.items():
        print(f'\n--------------------- \n{name} Parameters \n',
              json.dumps(params, indent=4), '\n--------------------- \n ')


def _parallel_context(parallel_params):
    """Return (context_manager, parallel_context_or_None).

    joblib Parallel context if process-parallel is requested, else nullcontext.
    Use as:  ctx, pc = _parallel_context(pp);  with ctx: ... parallel_context=pc
    """
    from contextlib import nullcontext
    from joblib import Parallel
    from data.utils import init_with_valid_kwargs

    use_ctx = (parallel_params.get('do_parallel')
               and not parallel_params.get('individual_worker_pools'))
    ctx = init_with_valid_kwargs(Parallel, **parallel_params) if use_ctx else nullcontext()
    return ctx, (ctx if use_ctx else None)


# ─── MAPPING ENTRY POINT ─────────────────────────────────────────────────────

def run(data_params, preproc_params, register_params, align_params, sensor_params,
        visualization_params, flann, parallel_params, feature_params, roma_params, **kwargs):

    # 0. Prepare run ###################################################################################################
    _prepare_run(parallel_params, dict(
        Data=data_params, Sensor=sensor_params, Preprocessing=preproc_params,
        Registration=register_params, Alignment=align_params,
        Visualization=visualization_params))

    from SIFcam.pipeline import process_sifcam
    from SIFcam.visual import visualize
    from align.align import align
    from data.data import Datastruct
    from match.register import register_images

    flann.update(alignment_dim=3)

    os.makedirs(pjoin(data_params['result_path'], 'mapping_data'), exist_ok=True)
    print("#####################################################################\n")
    ####################################################################################################################

    # 1. SIF image generation (calibrate → pair → reflectance → SIF) — delegated
    print("#####################################################################")
    print("SIF image generation starts now by registering C757-C760 pairs \n")

    ctx, pc = _parallel_context(parallel_params)
    with ctx:
        uav_data = process_sifcam(data_params, preproc_params, sensor_params, flann,
                                  parallel_params, feature_params, roma_params,
                                  compute_reflectance=True, compute_features=True,
                                  parallel_context=pc)

    print("#####################################################################\n")
    ####################################################################################################################

    hglobal_path = pjoin(data_params['result_path'], 'mapping_data', 'HGlobal.npy')
    x_path = pjoin(data_params['result_path'], 'mapping_data', 'x_optim_params.npy')
    match_matrix_path2 = pjoin(data_params['result_path'], 'mapping_data', 'match_matrix_final.pkl')

    # 2. Registering images ###########################################################################################
    print("#####################################################################")
    print("Image registration starts now \n")

    assert not (align_params['load'] and not register_params['load']), \
                'Alignment must be run and cannot be loaded if registration is changed'

    if not align_params['load']:
        match_matrix_path = pjoin(data_params['result_path'], 'mapping_data', 'match_matrix_pre_align.pkl')
        from_file = match_matrix_path if register_params['load'] else None

        data = Datastruct(uav_data, from_file=from_file, **register_params)
        if from_file is None:
            from SIFcam.features import ensure_features_in_memory
            ensure_features_in_memory(uav_data.data)
            register_images(data=data,
                            flann=flann,
                            parallel_params=parallel_params,
                            **feature_params,
                            **register_params)

        if register_params['write']:
            data.to_file(match_matrix_path)

        print("#####################################################################\n")
        ####################################################################################################################

        # 3. Aligning images ###############################################################################################
        print("#####################################################################")
        print("Estimation of HGlobal starts now \n")

        if align_params['resume_optimization']:
            assert os.path.exists(x_path), 'There is no existing checkpoint from which optimization can be restarted'
            init_x = np.load(x_path)
            data = Datastruct(uav_data, from_file=match_matrix_path2, **register_params)
            init_H = np.load(hglobal_path)[data.load_indices]

        else:
            init_x = None
            init_H = None

        params = uav_data.processing_params
        params.update(feature_params)
        params.update(align_params)
        params.update(visualization_params)

        data, HGlobal, x = align(data=data,
                                 **params,
                                 min_n_correspondences=register_params['min_n_correspondences'],
                                 min_movement=register_params['min_movement'],
                                 init_x=init_x,
                                 init_H=init_H)

        if align_params['write']:
            np.save(hglobal_path, HGlobal)
            np.save(x_path, x)
            data.to_file(match_matrix_path2)

    else:
        data = Datastruct(uav_data, from_file=match_matrix_path2, **register_params)
        HGlobal = np.load(hglobal_path)[data.load_indices]

    print("#####################################################################\n")
    ####################################################################################################################

    # 4. Visualization #################################################################################################
    print("#####################################################################")
    print("Visualization starts now \n")
    if visualization_params['run']:
        if 'n_processes' in visualization_params and visualization_params['n_processes'] is not None:
            parallel_params.update(n_processes=visualization_params['n_processes'])

        visualize(data=data, HGlobal=HGlobal, **visualization_params, parallel_params=parallel_params)

    print("#####################################################################\n")
    ####################################################################################################################


# ─── CONFIG PARSING ──────────────────────────────────────────────────────────

def load_hparams_from_ckpt(ckpt_dir):
    """
    ckpt_dir: Verzeichnis mit .ckpt (z.B. last.ckpt / best).
    Gibt die im Checkpoint gespeicherten hparams als dict zurück,
    OHNE das Modell zu instanziieren.
    """
    import torch

    if os.path.isfile(ckpt_dir):
        ckpt_path = ckpt_dir
    else:
        cands = sorted(glob.glob(os.path.join(ckpt_dir, '*.ckpt')))
        if not cands:
            raise FileNotFoundError(f'No .ckpt found in {ckpt_dir}')
        # last.ckpt bevorzugen, sonst neueste
        last = [c for c in cands if c.endswith('last.ckpt')]
        ckpt_path = last[0] if last else cands[-1]

    obj = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    hparams = dict(obj.get('hyper_parameters', {}))
    hparams['_ckpt_path'] = ckpt_path   # zur Nachverfolgung
    return hparams


def deep_update(dest, src):
    """
    Recursively update ``dest`` with the contents of ``src``.

    * If a key in ``src`` maps to a dictionary, the corresponding value in ``dest``
      is also turned into a dictionary (created if it does not exist) and the
      recursion continues.
    * Otherwise the value from ``src`` overwrites whatever is stored in ``dest``.
    * The function mutates ``dest`` in‑place and returns ``None`` – this mirrors the
      behaviour of ``dict.update`` while adding recursion.
    """
    for key, src_val in src.items():
        if isinstance(src_val, dict):
            # Make sure the destination has a dict to merge into
            dest_val = dest.get(key)
            if not isinstance(dest_val, dict):
                dest[key] = {}                # create a fresh dict if missing / wrong type
                dest_val = dest[key]
            deep_update(dest_val, src_val)   # recurse
        else:
            dest[key] = src_val               # leaf – simple overwrite


def read_config(config_path):
    """
    Load the *default* configuration from ``config/default_config.yaml`` and
    overlay the user supplied ``config_path`` on top of it.

    The merge is **deep**, i.e. nested dictionaries are merged recursively.
    Missing sections in the default file are created on‑the‑fly so the result
    always contains a full configuration tree.

    Parameters
    ----------
    config_path:
        Path to a YAML file that contains user‑provided overrides.

    Returns
    -------
    dict
        The resulting configuration dictionary.
    """
    default_file = pjoin(os.path.dirname(__file__), "config", "default_config.yaml")
    default_params = read_params(default_file, need_all=True)
    user_params    = read_params(config_path)

    deep_update(default_params, user_params)
    return default_params


def get_from_dict(dic, keys, need_all=False):
    ret = dict()

    for key in keys:
        if need_all:
            ret[key] = dic.get(key, None)

        elif not need_all and key in dic:
            ret[key] = dic[key]

        else:
            pass

    return ret
