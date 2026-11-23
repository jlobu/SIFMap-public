<!--
SPDX-FileCopyrightText: © 2025 Forschungszentrum Jülich GmbH
SPDX-FileContributor: Armagan Elibol
SPDX-FileContributor: Christian Hirt
SPDX-FileContributor: Jim Buffat

SPDX-License-Identifier: GPL-3.0-or-later
-->

# SIFMap overview

SIFMap is a python package to perform SIF retrieval, image registration and mapping with images acquired by SIFcam.
SIFcam is a UAV camera set-up allowing for high-throughput estimation of sun-induced fluorescence (SIF) from precise radiance measurements at 757 and 760 nm (see [Kneer et al. 2023](https://www.doi.org/10.1109/JSEN.2023.3297054)). 

The processing chain for SIFcam implemented in SIFMap is based on four steps: preprocessing, image registration, mapping and visualization. 
The individual processing steps are implemented independently such that SIFMap may be adapted to process and map images acquired by other camera systems as well.
SIFMap exhibits a significant level of parallelization and efficiency increases due to cached _numba_ compilation. 

The channel-matching step of the preprocessing can additionally be driven by a learned dense matcher (_RoMa_, see
[Channel matching with RoMa](#channel-matching-with-roma)) which can be fine-tuned on your own SIFcam data
(see [Fine-tuning RoMa](#fine-tuning-roma)).


## Outline of the SIFMap processing chain
### SIFcam acquisition preprocessing
The preprocessing step involves flat fielding (flat field correction), radiance calibration, and an atmospheric correction that gains reflectance at 760 and 757 nm and the SIF retrieval.
The 757 and 760 nm images are paired in this step to correct for viewing angle differences in the acquisitions of the two SIFcam cameras.
Pairing is a multi-stage process; each stage is individually switchable in `preprocessing_params`:

1. **Radiometric calibration.** Dark subtraction, flat-fielding and gain application produce physical radiances.
   Optional per-band blurring (`radiance_blur_config`, methods `gaussian` or `bilateral`) equalizes the different noise
   levels and motion-blur strengths of the two channels *before* any matching is attempted. The legacy key
   `radiance_gaussian_blur` is still accepted and converted internally into a `radiance_blur_config`.
2. **Geometric channel matching** (`pairing_transform_type`):
   * `projective` — RANSAC-based SIFT matching with optional metric finetuning.
   * `roma` — learned dense matching with RoMa (see below).
3. **Motion-blur compensation** (`pairing_motion_blur_estimation`). Patch-wise motion blur is estimated from the
   aligned pair by fitting a sub-pixel linear motion kernel, and the sharp channel is blurred accordingly so that both
   channels share the same effective PSF. The estimated length/angle fields are written to `MOTION_BLUR/` as
   two-channel arrays (`[length_px, angle_deg]`).
4. **Optical flow refinement** (`pairing_optical_flow_refinement`, currently `farneback`). Applied after geometric
   matching on CLAHE-normalized channels; the slave band is warped onto the master band (`pairing_master_band`).
5. **Padding and masking** (`pairing_pad_aligned_channels`). Warped channels are cropped to their valid overlap by
   default. With this option enabled they are padded back to the original frame with `NaN` borders, and the sensor
   exclusion masks (`mask` in `sensor_calib.yaml`) are applied in the corresponding coordinate frame.

All substeps are defined in the `SIFcam` class in `SIFcam/data.py`. Masking is non-destructive: mask definitions are
resolved into boolean maps (`SIFcam.mask_mask`) and only turned into `NaN` at the end of the pairing stage.

Per-pair outputs of the preprocessing are `RADIANCE/`, `RADIANCE_nonmatched/`, `REFLECTANCE/`,
`REFLECTANCE_nonmatched/`, `IRRADIANCE/`, `FLUO/` and, depending on the options above, `MOTION_BLUR/` and `PROJ_MAT/`
(the per-pair band-matching transform as `.npy`).

### Registration
In this step spatial relationships between images are detected by finding probable feature matches in different images.
It is implemented as parallelized projective matching of RANSAC-based SIFT features without any restrictions on the order on the sorting of the input images.
The SIFT features are created from reflectance of the 757 nm channel (can be changed optionally) with CLAHE-improved contrast. 
The registration step is implemented in the module `match`.

### Alignment
With the alignment step, SIFMap recovers the global homography of all SIFcam images. This step boils down to a least-squares
minimization of the symmetric transfer error with a preimplemented and numba-cached jacobian (in `align/jacobians.py`)
The alignment step is implemented in `align`.

### Visualization
The visualization step produces mosaics of SIF and reflectance with pixels in overlapping regions selected according to 
user specified aggregation methods (see `visualization_params.aggregation_methods`). Currently implemented methods are
* choosing the pixel value from the image with the closest image center (`closest`).
* choosing the maximum, mean or minimum value (`min`, `max`, `mean`).
* computing a weighted average with the weight of each overlapping image being 1/d, where d is the distance between the pixel and the image center (`closest_dist_weighted`).

Mosaics are exported as 600 dpi PNG previews with an automatically oriented color bar (horizontal for wide mosaics) and
as georeferenced TIFs. For SIF products the colour scale is anchored at zero.


## Process a SIFcam data set
### Configuration
To run the SIFMap processing chain, two configuration files must first be defined: a `config.yaml` and a `sensor_calib.yaml`. 
The _run configuration file_ `config.yaml` defines all options pertaining to the the processing chain. 
The _sensor configuration file_ `sensor_calib.yaml` defines paths to sensor calibration related files.
Templates for a _run configuration_ and a _sensor configuration files_ are provided in the data example included in this code package (in `example_data/01_mixed_crops_13062021`).
All parameters pertaining to these to configuration files are defined and explained in `CONFIGURATION.md`.
Note that user defined configuration files `config.yaml` will overwrite parameters defined in `conifg/default_config.yaml`.

### Required Files and Information
In addition to the SIFcam image pairs and the configuration files, SIFMap requires additional information to run. Again, for a practical example have a look at `example_data/01_mixed_crops_13062021/sensor_calib.yaml`. 
This includes 
1. the **flat fielding** parameterzation (see `example_data/01_mixed_crops_13062021/FFMap757.mat` and `FFMap760.mat`): these must be given as arrays with values ranging in [0, 1] formatted as mat files with the keys _FFmap757_ / _FFmap760_ or else as npy files. A standard set of flat fielding arrays are provided to you with the SIFcam set-up or here in the data example.
2. the **radiance calibration gain** (in mW nm-1 sr-1 m-2 / DN).
3. a set of **dark acquisitions** recorded immediately before or after flight
4. a set of **reflectance panel measurements** in the 757 and 760 nm channel allowing reflectance calibration. These are to be provided as matrices with row-wise measurements (first column is the reference, second the measurement). Practically, such measurements can be done after a first radiance preprocessing step of an image pair showing standardized panels.
5. **integration times** of the 757 and 760 nm channels given in ms.
6. **camera intrinsics** (`KMat`) — mandatory for `pairing_transform_type: 'epipolar'`, recommended in general.

### Run SIFMap
Create a venv from `requirements.txt` and activate it to run SIFMap.
To first gain the reflectance panel measurements to get reflectance calibration, call
```
python run_UAV_radiance_preprocessing.py config.yaml
```

Read out suitable radiance values over the panels and complete your `sensor_calib.yaml` file by updating `reflectance_calibration`. Then, run the full processing chain, calling
```
python run_UAV_processing.py config.yaml
```
to produce individual radiance, reflectance and SIF images as well as a non-geo-referenced mosaic of the data set.

Similarly, run 
```
python run_UAV_preprocessing.py config.yaml
```
to only produce individual radiance, reflectance and SIF images.

### Run SIFMap in a multi-workstation setup

It is recommended to run SIFMap through the provided docker/podman interface. 
IT ensures repeatability and a standardized configuration file management.
To set up a working environment, follow these steps for each group of datasets:
1. Adopt a specific data set shape, i.e.,

    ```text
    DATA_DIR/
    └── .../
        │
        ├── 01_CALIB_FILES_DIR/
        │   └── <campaign>/
        │       └── <flight>/
        │           ├── MW_CalibRef_760.mat
        │           ├── MW_CalibRef_757.mat
        │           ├── FFmap760.mat
        │           ├── FFmap757.mat
        │           ├── Radiometric_Coefficient*.mat
        │           └── dark*/
        │               └── ...
        │
        ├── 02_RAW_DATA_DIR/
        │   └── <campaign>/
        │       └── <flight>/
        │           └── <raw measurement files>
        │           └── ReadMe*
        │
        └── 03_PROCESSED_DATA_DIR/
            └── <generated processing results>
    ```
    on a server offering access to all users.
    Each user defines an environment configuration by copying and adapting `config/default_dataset_config.yaml`.

2. Each user installs docker/podman, copies the `config/env_config_template.sh` 
   and adapts it to map to the user specific paths and root of the dataset group `DATA_DIR`.
   A docker file and a detailed step-by-step introduction to the set-up of the SIFMap environment for the 
   unexperienced user is provided in `docker/Dockerdetails.md`.
 
3. Define config and sensor calibration files. With this set-up, use mounted directory names `data`, `app` and `user` 
   in the path definitions to refer to `env_config.DATA_DIR`, `env_config.USER_DIR` and `env_config.REPO_DIR`. \
   If needed, run the script `scripts/generate_config_files/generate_config_files.sh` to quickly generate config files
   for all datasets and all users under `dataset_config.BASE_DIR` derived from a base config `base_config.yaml`, e.g., 
   ```
    # For use with podman/docker
    bash scripts/generate_config_files/generate_config_files.sh \
            -s .../path/to/dataset_config.sh \
            -e .../path/to/env_config.sh \
            -c .../path/to/dir/containing/base_config \
            -o output_name \
            -d
    ```
    Note this can be done for a non-docker / non-podman setup as well
    ```
    # No docker/podman
    bash scripts/generate_config_files/generate_config_files.sh \
            -s .../path/to/your/dataset_config.sh \
            -c .../path/to/dir/containing/base_config \
            -o output_name

    ```
   In this case it will not use `env_config.DATA_DIR`, `env_config.USER_DIR` and `env_config.APP_DIR` to 
   generate user-independent config_files.
   The command will create all config files and a batch call under `dataset_config.OUTPUT_PROCESSING_DIR_REL/output_name`.
   Path placeholders inside `roma_params` (e.g. a checkpoint under `user/...`) are mapped to the mounted directories in
   the same way as every other path.

4. SIFMap can then be run with
    ```
    bash docker/SIFMap_runner.sh -c .../path/to/env_config.sh process /user/path_to_config_files/config.yaml
    ```
    Replace _process_ with _preprocess\_radiance_ or _preprocess_ to achieve the commands described earlier.
    See the documentation in `docker/SIFMap_runner.sh` for more information.

__Note__ that we provide a script `docker/run_wo_docker.sh` that let's you run SIFMap in the same way as in point 4 making 
use of standardized config files with the paths defined on your `data_config` even without a docker/podman installation. 
See the documentation in this script for more information.


## Channel matching with RoMa

The two SIFcam channels are matched by a single homography in the classical pipeline. The underlying assumption of planar
feature points breaks down at low flight altitudes, when the canopy structure in viewing direction becomes significant.

SIFMap can therefore replace the geometric pairing by **RoMa** , a learning-based dense matcher (DINOv2 features refined
by a `ConvRefiner`, provided by the [`romatch`](https://pypi.org/project/romatch/) package) \[1\]. RoMa estimates a dense,
non-parametric flow between the two channels and thus models the residual deformation that a homography cannot express.

**How to activate it**

* Set `preprocessing_params.pairing_transform_type: 'roma'`.
* Point `roma_params.ckpt` to a fine-tuned PyTorch-Lightning checkpoint (see below for finetuning). 
  If `ckpt` is `null`, the unmodified pre-trained `roma_outdoor` model is
  used.

**Ordering of the stages.** The model hyper-parameter `on_matched` controls where RoMa is applied:

* `on_matched: true` — a classical projective pass (optical flow disabled) runs first and removes the bulk of the
  parallax; RoMa then refines the already matched channels in `RADIANCE/`, followed by motion-blur estimation and
  optical-flow refinement.
* `on_matched: false` — RoMa operates directly on the calibrated, non-matched radiances in `RADIANCE_nonmatched/`.


## Fine-tuning RoMa

The `roma/` package contains a complete training stack (Hydra configuration, PyTorch-Lightning module, MLflow logging)
for adapting RoMa to SIFcam imagery. The model must learn to align the 757 and 760 nm
channels of a pair despite their radiometric and blur differences, without access to ground-truth correspondences.

### 1. Prepare the data

Training pairs are read from *already calibrated* datasets, i.e. the output of a previous preprocessing run. Each entry
of `data.train_dir` / `data.val_dir` is a flight directory; the sub-directory actually read is

* `RADIANCE/` when `model.on_matched: true`
* `RADIANCE_nonmatched/` when `model.on_matched: false`

Paths may be absolute or relative to `paths.data_base_dir`. Pairs are reconstructed from file names with
`data.cam760_regex`, `data.cam757_regex` and `data.datatake_regex`, exactly as in the main pipeline.

Blurred frames degrade training more than they degrade the classical pipeline, because the model will happily learn to
"explain" a mismatch as blur. Filter them with `data.sharpness_top_k` (keep the _k_ sharpest pairs) or
`data.sharpness_min_pct` (drop the dull _p_ percent), scored by the variance of the Laplacian on the 760 nm band.

### 2. Configure and launch

All training options live under `roma/config/` (Hydra groups `data`, `model`, `training`, `paths`):

```
python roma/train.py \
    training=finetune \
    data=finetune \
    paths=paths
```

Checkpoints are written to `<paths.out_dir>/<training.mlflow_experiment>/<mlflow run id>/` as
`epoch_XXX_val0.1234.ckpt` plus a `last.ckpt`; the directory and the best/last checkpoint paths are also attached as
MLflow tags by `LogCkptPathToMLflow`. `ModelCheckpoint` and `EarlyStopping` monitor `val/loss`.


### 3. Finetuning Loss

RoMa is trained without ground-truth correspondences.
The supervisory signal is derived entirely from the photometric
consistency of the two channels after warping, weighted by the
model's own certainty estimate.

**Notation.** Let $I_A$ and $I_B$ denote the (normalized) master
and slave radiance patches, $f_{A\to B}$ the predicted dense flow,
and $c_{A\to B}\in[0,1]$ the associated per-pixel certainty.
We write $\mathcal{W}(I,f)$ for differentiable bilinear
grid-sampling of $I$ at the locations defined by $f$, and
$\hat{I}_{B\to A}=\mathcal{W}(I_B,f_{A\to B})$ for the slave
warped into the master frame.

**Normalization.** Before comparison, both images are mapped to
zero-mean, unit-variance patches. The default (`norm_mode: local`)
applies a windowed normalization:

$$
\tilde{I}(p) = \frac{I(p) - \mu_w(p)}
  {\sqrt{\max(\sigma_w^2(p),\;\epsilon)}}, \qquad
\mu_w(p) = \frac{1}{w^2}\sum_{q \in \mathcal{N}_w(p)} I(q)
$$

where $\mathcal{N}_w(p)$ is a $w\times w$ window centred at $p$
(default $w=32$). This makes the loss invariant to the radiometric
offset and gain difference between the two channels.

**Pair loss.** The core alignment objective is a
certainty-weighted photometric discrepancy between the master and
the warped slave:

$$
\mathcal{L}_{\text{pair}}(I_A,\,\hat{I}_{B\to A},\,c)
= \frac{\sum_p\,c(p)\;\ell\!\bigl(\tilde{I}_A(p),\;
    \widetilde{\hat{I}}_{B\to A}(p)\bigr)}
       {\sum_p\,c(p)}
$$

where $\ell$ is the per-pixel loss kernel. The `mixed` mode
(used in `training=finetune`) combines two terms:

$$
\ell_{\text{mixed}} = w_{\text{pix}}\,\lVert \tilde{I}_A - \widetilde{\hat{I}}_{B\to A} 
\rVert_2^2 + w_{\nabla}\,\lVert \nabla\tilde{I}_A - \nabla\widetilde{\hat{I}}_{B\to A} \rVert_1
$$

with $\nabla$ the Scharr gradient-magnitude operator.
The gradient term is invariant to residual monotone radiometric
differences (e.g. CLAHE artefacts) that survive normalization,
while the pixel term anchors absolute alignment.


**Certainty supervision.** The certainty map must not collapse to
zero (which would trivially nullify the loss). A
*Floor penalty* (default, `cert_supervision: floor`) is therefore introduced.

$$
\mathcal{L}_{\text{cert}}^{\text{floor}} =
  \lambda_{\text{cert}}\;\bigl[\max(0,\;\tau - \bar{c})\bigr]^2
$$

where $\bar{c}$ is the mean certainty and $\tau$ the floor
threshold.


**Total objective.**

$$
\boxed{\mathcal{L} = \mathcal{L}_{\text{align}} + \mathcal{L}_{\text{cert}}}
$$

Only the `ConvRefiner` decoder stages selected by
`training.train_stage`
receive gradients; the DINOv2 backbone and coarse matcher remain
frozen throughout finetuning.


### 4. Deploy the result

Set the checkpoint in the run configuration:

```yaml
preprocessing_params:
  pairing_transform_type: 'roma'

roma_params:
  ckpt: user/checkpoints/<experiment>/<run_id>/last.ckpt
```

Any model option may be overridden there (e.g. `clahe: 3.0`, `tile_size: 1024`); explicit configuration wins over the
checkpoint's stored hyper-parameters.


# Data example
We provide a small data example with calibration files in `example_data/01_mixed_crops_13062021`. 
Adapt the configuration and sensor calibration files and run, as detailed above, 
```
python run_UAV_processing.py example_data/01_mixed_crops_13062021/config.yaml
```
or 
```
bash docker/SIFMap_runner.sh -c .../path/to/env_config.sh example_data/01_mixed_crops_13062021/config.yaml
```
to test your setup.

We provide larger dataset examples [here](https://doi.org/10.26165/JUELICH-DATA/2KDXUL). 
Additionally, a dataset of individual SIFcam images, unsuited for mapping, 
can be found [here](https://doi.org/10.26165/JUELICH-DATA/TCRO1L).
See the accompanying journal publication [here](https://doi.org/10.1016/j.softx.2026.103065) for SIFMap performance 
statistics reached on these datasets.



# License
The software contained in this repository is licensed under GPL-3.0 or later.
The data under `example_data` is licensed under CC-BY-NC-ND 4.0.
SIFMap depends on third-party libraries licensed under BSD, MIT, and Apache-2.0.

# References
\[1\]  Edstedt, J., Sun, Q., Bökman, G., Wadenbäck, M., & Felsberg, M. (2024). RoMa: Robust Dense Feature Matching. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 19790–19800. https://doi.org/10.1109/CVPR52733.2024.01871
