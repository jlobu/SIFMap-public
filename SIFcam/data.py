# SPDX-FileCopyrightText: © 2025 Forschungszentrum Jülich GmbH
# SPDX-FileContributor: Armagan Elibol
# SPDX-FileContributor: Christian Hirt
# SPDX-FileContributor: Jim Buffat <j.buffat@fz-juelich.de>
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
SIFcam: radiometric processing only.

Responsibilities:
  1. Sensor calibration (dark subtraction, flat fielding, radiance gain)
  2. Reflectance derivation
  3. Fluorescence (SIF) retrieval via FLD

Geometric pairing, optical flow, motion blur, and post-alignment
are handled by SIFcam.pairing.
"""

import os

from SIFcam.utils import pad_to_original, mask_to_frame, def_to_mask

os.environ["OPENCV_LOG_LEVEL"] = "ERROR"   # must precede import cv2
import cv2
import numpy as np
import yaml
import scipy.io as scio
from os.path import join as pjoin
from functools import partial
import re
from skimage import transform

from data.data import _ImageData
from data.utils import (
    run_jobs, init_with_valid_kwargs, replace_ext, write_tif,
    profile, save, load_image, get_from_dict,
)
from SIFcam.io import PairIO, resolve, clean_dictionary
from SIFcam.utils import def_to_mask, apply_radiance_blur


class SIFcam(_ImageData):
    """
    Radiometric processor for SIFcam image pairs.

    Produces: calibrated radiance, reflectance, irradiance, and SIF.
    Does NOT perform geometric pairing — see SIFcam.pairing.
    """

    RADIANCE_KEYS = ('rawRad757', 'rawRad760', 'Rad757', 'Rad760')
    REFLECTANCE_KEYS = ('Refl757', 'Refl760', 'Irr757', 'Irr760')
    DEPTH_KEYS = ('Depth',)
    FLUO_KEYS = ('Fluo',)

    def __init__(self, dataset_path, result_path, sensor_params,
                 camera_regex='', datatake_regex='',
                 sif_computation_method='fld',
                 parallel_params=None, **kwargs):

        super().__init__()
        self.BASE_KEYS += list(self.RADIANCE_KEYS + self.REFLECTANCE_KEYS
                               + self.FLUO_KEYS + self.DEPTH_KEYS + ('H', 'FAILURE'))

        self.dataset_path = dataset_path
        self.result_path = result_path

        # ── FIX: resolve and store blur config ──
        blur_cfg = kwargs.get('radiance_blur_config')
        if blur_cfg is None:
            rb = kwargs.get('radiance_gaussian_blur') or {}
            blur_cfg = {k: dict(method='gaussian', sigma=v)
                        for k, v in rb.items() if v}
        self.radiance_blur_config = blur_cfg or {}
        # ─────────────────────────────────────────

        if parallel_params is None:
            parallel_params = dict(do_parallel=False)
        self.parallel_params = parallel_params

        self.processing_params = self._load_sensor_config(**sensor_params)
        self._ids, self._paths, self._dark = self._discover_data(
            dataset_path, self.processing_params['DarkPath'],
            camera_regex, datatake_regex,
        )
        self.dark757, self.dark760 = self._compute_dark(
            self.processing_params['DarkPath'], self._dark
        )

        # add all needed parameters
        self.processing_params['dark757'] = self.dark757
        self.processing_params['dark760'] = self.dark760
        self.processing_params['radiance_blur_config'] = self.radiance_blur_config
        self.processing_params['sif_computation_method'] = sif_computation_method

        self.removed_paths = []
        self.removed_ids = []
        self._data = self.setup(self._paths, self._ids)
        self.removed_save_data = []
    
    # ─── PUBLIC API ──────────────────────────────────────────────────────────
     
    @profile()
    def compute_radiance(self, load_data=True, write=True,
                         keep_data_in_memory=True, write_nonmatched=False, 
                         parallel_context=None):
        """Stage 1 only: dark + flat field + radiance gain. Leaves Rad757/Rad760
        on the dict (paths or arrays per keep policy). Used by the orchestrator
        before pairing."""
        self._data, remove = self._process_radiance(
            load=load_data, write=write,
            keep_data_in_memory=keep_data_in_memory,
            write_nonmatched=write_nonmatched,
            parallel_context=parallel_context)
        self.remove(remove)
        return self
    
    @profile()
    def compute_reflectance_fluorescence(self, load_data=True, write=True,
                                         keep_data_in_memory=True,
                                         write_nonmatched=False, parallel_context=None):
        self._data, remove = self._process_reflectance_fluorescence(
            load=load_data, write=write,
            keep_data_in_memory=keep_data_in_memory,
            write_nonmatched=write_nonmatched,
            parallel_context=parallel_context)

        self.remove(remove)
        self._is_initialized = True
        return self

    # ─── RADIANCE CALIBRATION ────────────────────────────────────────────────

    def _process_radiance(self, load, write, keep_data_in_memory, write_nonmatched, 
                          parallel_context):
        jobs = [partial(SIFcam._calibrate_pair, self._data[i], self.processing_params,
                        self.get_paths(i),
                        load=load, write=write,
                        keep_data_in_memory=keep_data_in_memory,
                        write_nonmatched=write_nonmatched)
                for i in range(len(self._data))]

        self._data = list(run_jobs(jobs, **self.parallel_params,
                                   parallel_context=parallel_context))

        # ensure shape exists even when radiance was loaded, not recomputed
        for i, pair_data in enumerate(self._data):
            if 'shape' not in pair_data:
                pair_data['shape'] = load_image(self.get_paths(i)['radnm'][0],
                                                divide_by=None).shape

        remove = tuple(pd.get('FAILURE') is not None for pd in self._data)
        return self._data, remove

    @staticmethod
    def _calibrate_pair(pair_data, processing_params, paths,
                        load=True, write=True, keep_data_in_memory=False,
                        write_nonmatched=False):
        io = PairIO(pair_data, keep_data_in_memory)
        raw = paths['raw']

        inputs = [('rawRad760', raw[0]), ('rawRad757', raw[1])]

        if write_nonmatched:
            outputs = [('Rad760', paths['radnm'][0]), ('Rad757', paths['radnm'][1])]
        else:
            outputs = [('Rad760', paths['rad'][0]), ('Rad757', paths['rad'][1])]

        def _compute(pd):
            raw760 = pd['rawRad760'].astype(float)
            raw757 = pd['rawRad757'].astype(float)

            minV757, minV760 = np.nanmin(raw757), np.nanmin(raw760)
            raw760 = np.maximum(raw760 - processing_params['dark760'], minV760)
            raw757 = np.maximum(raw757 - processing_params['dark757'], minV757)
            pd['rawRad760'], pd['rawRad757'] = raw760, raw757

            pd['Rad757'] = SIFcam._apply_gain(raw757, processing_params['FFmap757'],
                                              processing_params['Int757'], processing_params['g757'])
            pd['Rad760'] = SIFcam._apply_gain(raw760, processing_params['FFmap760'],
                                              processing_params['Int760'], processing_params['g760'])

            apply_radiance_blur(pd, processing_params.get('radiance_blur_config'))

            mask = processing_params.get('mask')
            pd['mask757'] = def_to_mask(pd['Rad757'], mask['757'] if mask else None)
            pd['mask760'] = def_to_mask(pd['Rad760'], mask['760'] if mask else None)
            pd['shape'] = pd['Rad760'].shape
            return pd

        pair_data = io.run_stage(inputs, outputs, _compute,
                                 load=load, write=write, input_divide_by=None)

        if write_nonmatched:
            pair_data['Rad760_nonmatched'] = paths['radnm'][0]
            pair_data['Rad757_nonmatched'] = paths['radnm'][1]
        else:
            # arrays stay in pair_data['Rad757'] / ['Rad760'] after run_stage
            # (keep_data_in_memory=True or PairIO retains them before pairing overwrites)
            pair_data['Rad760_nonmatched'] = pair_data['Rad760']
            pair_data['Rad757_nonmatched'] = pair_data['Rad757']

        return pair_data

    @staticmethod
    def _apply_gain(raw, flat_field, integration_time, gain):
        resize_factor = raw.shape[0] / flat_field.shape[0]
        resized_ff = transform.resize(
            flat_field,
            (int(flat_field.shape[0] * resize_factor),
             int(flat_field.shape[1] * resize_factor)),
        )
        return gain / integration_time * (raw * resized_ff)

    # ─── REFLECTANCE & FLUORESCENCE ──────────────────────────────────────────

    def _process_reflectance_fluorescence(self, load, write,
                                          keep_data_in_memory, parallel_context,
                                          write_nonmatched=False):
        jobs = [partial(SIFcam._compute_reflectance_fluorescence, self._data[i],
                        self.processing_params, paths=self.get_paths(i),
                        load=load, write=write,
                        keep_data_in_memory=keep_data_in_memory,
                        write_nonmatched=write_nonmatched)
                for i in range(len(self._data))]

        self._data, remove = zip(*run_jobs(jobs, **self.parallel_params,
                             parallel_context=parallel_context))

        # ensure shape exists even when radiance was loaded, not recomputed
        for i, pair_data in enumerate(self._data):
            if 'shape' not in pair_data:
                pair_data['shape'] = load_image(self.get_paths(i)['rad'][0],
                                                divide_by=None).shape

        return self._data, remove

    @staticmethod
    def _compute_reflectance_fluorescence(pair_data, processing_params, paths,
                                          load, write, keep_data_in_memory,
                                          write_nonmatched=False):
        io = PairIO(pair_data, keep_data_in_memory)
        rad, refl, irr = paths['rad'], paths['ref'], paths['irr']
        rad_nm, refl_nm = paths['radnm'], paths['refnm']

        inputs = [('Rad760', rad[0]), ('Rad757', rad[1])]
        outputs = [('Refl760', refl[0]), ('Refl757', refl[1]),
                   ('Irr760', irr[0]), ('Irr757', irr[1]),
                   ('Fluo', paths['fluo'])]

        if write_nonmatched:
            inputs += [('Rad760_nonmatched', rad_nm[0]), ('Rad757_nonmatched', rad_nm[1])]
            outputs += [('Refl760_nonmatched', refl_nm[0]), ('Refl757_nonmatched', refl_nm[1])]

        def _compute(pd):
            _, pd['Irr760'], pd['Refl760'] = SIFcam._derive_reflectance(
                pd['Rad760'], processing_params['panel_vals_760'], processing_params['ref_vals_760'])
            _, pd['Irr757'], pd['Refl757'] = SIFcam._derive_reflectance(
                pd['Rad757'], processing_params['panel_vals_757'], processing_params['ref_vals_757'])

            if write_nonmatched:
                _, _, pd['Refl760_nonmatched'] = SIFcam._derive_reflectance(
                    pd['Rad760_nonmatched'], processing_params['panel_vals_760'], processing_params['ref_vals_760'])
                _, _, pd['Refl757_nonmatched'] = SIFcam._derive_reflectance(
                    pd['Rad757_nonmatched'], processing_params['panel_vals_757'], processing_params['ref_vals_757'])

            SIFcam._compute_sif(pd, processing_params.get('sif_computation_method', 'fld'))
            return pd

        return io.run_stage(inputs, outputs, _compute, load=load, write=write), False

    @staticmethod
    def _derive_reflectance(rad, panel_radiance, reflectance_reference):
        """Linear fit radiance → reflectance, derive irradiance."""
        p = np.polyfit(panel_radiance, reflectance_reference, 1)
        refl = np.polyval(p, rad).clip(0, 1)

        # Irradiance: invert the fit at reference=1
        p_inv = np.polyfit(reflectance_reference, panel_radiance, 1)
        irr = np.ones_like(rad) * np.polyval(p_inv, 1.0)

        return refl * irr, irr, refl

    @staticmethod
    def _compute_fld(pair_data):
        """Fluorescence Line Difference (FLD) SIF retrieval."""
        I0, I1 = pair_data['Irr757'], pair_data['Irr760']
        Re0, Re1 = pair_data['Refl757'], pair_data['Refl760']

        subsI = I0 - I1
        CRatio = (I0 * I1) / subsI
        pair_data['Fluo'] = (Re1 - Re0) * CRatio

    @staticmethod
    def _compute_sif(pair_data, method="fld"):
        if method == "fld":
            return SIFcam._compute_fld(pair_data)
        else:
            raise ValueError(f"Unknown SIF method: {method!r}")

    # ─── SENSOR CONFIG LOADING ───────────────────────────────────────────────

    def _load_sensor_config(self, sensor_calibration_config, **kwargs):
        with open(sensor_calibration_config) as f:
            config = yaml.safe_load(f)
        default_path = pjoin(os.path.dirname(__file__),
                             '../config/default_sensor_calib.yaml')
        with open(default_path) as f:
            default = yaml.safe_load(f)

        required = ('flat_field', 'radiance_calibration', 'dark_acquisitions',
                    'KMat', 'reflectance_calibration', 'integration_times', 'mask',
                    'stereo')
        params = get_from_dict(default, required, need_all=True)
        params.update(get_from_dict(config, required))
        params['KMat'] = np.asarray(params['KMat'])

        self._load_flat_fields(params)
        self._load_reflectance_calibration(params)
        self._load_radiance_gains(params)

        params['DarkPath'] = params['dark_acquisitions']
        params['Int760'] = params['integration_times']['760']
        params['Int757'] = params['integration_times']['757']
        params['mask'] = self._clean_masks(params['mask'])
        params.update(kwargs)
        return params

    def _load_flat_fields(self, params):
        for band in ('757', '760'):
            path = params['flat_field'][band]
            key = f'FFmap{band}'
            if path.endswith('.mat'):
                params[key] = scio.loadmat(path)[key]
            else:
                params[key] = np.load(path)

    def _load_reflectance_calibration(self, params):
        rc = params['reflectance_calibration']
        for band in ('757', '760'):
            entry = rc[band]
            if isinstance(entry, dict) and 'panel_measurements' in entry:
                data = scio.loadmat(entry['panel_measurements'],
                                    variable_names=['MW_ROI', 'STD_ROI'])
                params[f'panel_vals_{band}'] = np.squeeze(data['MW_ROI'].T)
                params[f'ref_vals_{band}'] = np.array(
                    list(entry['reference'].values()))
            else:
                arr = np.asarray(entry)
                params[f'ref_vals_{band}'] = arr[:, 0]
                params[f'panel_vals_{band}'] = arr[:, 1]

    def _load_radiance_gains(self, params):
        rc = params['radiance_calibration']
        if isinstance(rc, str):
            data = scio.loadmat(rc, variable_names=['g760', 'g757'])
            params['g760'], params['g757'] = data['g760'], data['g757']
        else:
            params['g760'] = rc['760']
            params['g757'] = rc['757']

    @staticmethod
    def _clean_masks(mask):
        if mask is None:
            return None
        return {band: clean_dictionary(mask[band]) for band in ('757', '760')}

    # ─── DATA DISCOVERY ──────────────────────────────────────────────────────

    def _discover_data(self, base_path, dark_path, camera_regex, datatake_regex):
        fils = os.listdir(base_path)
        datatake_ids = self._match_regex(fils, datatake_regex)
        uniqs, mapping = np.unique(datatake_ids, return_inverse=True)
        groups = {v: np.where(mapping == k)[0] for k, v in enumerate(uniqs)}

        groups.pop('', None)
        groups = {k: v for k, v in groups.items() if len(v) == 2}

        paths = []
        for key, idx in groups.items():
            key_fils = np.asarray(fils)[idx]
            f760 = key_fils[self._match_regex(key_fils, camera_regex['760']) != '']
            f757 = key_fils[self._match_regex(key_fils, camera_regex['757']) != '']
            if len(f760) != 1 or len(f757) != 1:
                raise ValueError(f'Datatake {key}: expected 1 file per band, '
                                 f'got {len(f760)}/760 and {len(f757)}/757')
            paths.append((pjoin(base_path, f760[0]), pjoin(base_path, f757[0])))

        dark_files = {
            band: np.asarray(os.listdir(dark_path))[
                self._match_regex(os.listdir(dark_path), camera_regex[band]) != ''
            ]
            for band in ('757', '760')
        }
        return list(groups.keys()), paths, dark_files

    @staticmethod
    def _compute_dark(dark_path, files):
        def _mean_dark(fils):
            maps = [cv2.imread(pjoin(dark_path, f), cv2.IMREAD_UNCHANGED).astype(float)
                    for f in fils]
            return np.nanmean(maps, axis=0)
        return _mean_dark(files['757']), _mean_dark(files['760'])

    @staticmethod
    def _match_regex(fils, regex):
        results = []
        for fil in fils:
            matches = re.findall(regex, fil)
            if len(matches) > 1:
                raise ValueError(f'Ambiguous regex match for {fil}: {matches}')
            results.append(matches[0] if matches else '')
        return np.asarray(results)

    # ─── PATH RESOLUTION ─────────────────────────────────────────────────────

    def get_paths(self, i):
        path760, path757 = self.paths[i]
        bn760, bn757 = os.path.basename(path760), os.path.basename(path757)

        def _dir(sub):
            return pjoin(self.result_path, sub)

        pair_data = self._data[i]
        return dict(
            raw=(path760, path757),
            rad=[replace_ext(pjoin(_dir('RADIANCE'), bn760)),
                 replace_ext(pjoin(_dir('RADIANCE'), bn757))],
            radnm=[replace_ext(pjoin(_dir('RADIANCE_nonmatched'), bn760)),
                   replace_ext(pjoin(_dir('RADIANCE_nonmatched'), bn757))],
            ref=[replace_ext(pjoin(_dir('REFLECTANCE'), bn760)),
                 replace_ext(pjoin(_dir('REFLECTANCE'), bn757))],
            refnm=[replace_ext(pjoin(_dir('REFLECTANCE_nonmatched'), bn760)),
                   replace_ext(pjoin(_dir('REFLECTANCE_nonmatched'), bn757))],
            irr=[replace_ext(pjoin(_dir('IRRADIANCE'), bn760)),
                 replace_ext(pjoin(_dir('IRRADIANCE'), bn757))],
            fluo=(replace_ext(pjoin(_dir('FLUO'), f'SIF_{pair_data["id"]}.tif'))
                  if 'id' in pair_data else None),
            proj_mat=replace_ext(pjoin(_dir('PROJ_MAT'), bn757), 'npy'),
            mb=replace_ext(pjoin(_dir('MOTION_BLUR'), bn760)),
            depth=replace_ext(pjoin(_dir('DEPTH'), bn760)),
        )

    # ─── INHERITED / BOILERPLATE ─────────────────────────────────────────────

    def __len__(self):
        return len(self._data)
    
    @property
    def shapes(self):
        return [p['shape'] for p in self._data]

    @property
    def data(self):
        return self._data

    @property
    def paths(self):
        return self._paths

    @property
    def ids(self):
        return self._ids

    def remove(self, remove):
        remove = [i for i, r in enumerate(remove) if r]
        self.removed_paths += [p for i, p in enumerate(self._paths) if i in remove]
        self.removed_save_data += [p for i, p in enumerate(self._data) if i in remove]
        self.removed_ids += [p for i, p in enumerate(self._ids) if i in remove]
        self._paths = [p for i, p in enumerate(self._paths) if i not in remove]
        self._data = [d for i, d in enumerate(self._data) if i not in remove]
        self._ids = [s for i, s in enumerate(self._ids) if i not in remove]
