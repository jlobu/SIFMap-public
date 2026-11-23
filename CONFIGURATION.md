# Configuration Reference

This document describes all configuration parameters used by the SIFMap processing pipeline.

## Notation

| Notation | Meaning |
|----------|---------|
| `bool` | Boolean value (`true` or `false`). |
| `path` | Path to an existing file or directory. |
| `null` | Parameter disabled or no value supplied. |
| `dict[key,value]<keys>` | YAML dictionary (mapping) over <keys>. |
| `arr` | 2d YAML array. |
| `<band>` | Spectral band identifier (currently `757` or `760`). |

---

# Run Configuration (`calib.yaml`)

## `data_params`

| Parameter | Type | Valid Values | Description                                                                                                                                                                                                                                                                              |
|-----------|------|--------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `dataset_path` | `path` | Existing directory | Directory containing the input dataset.                                                                                                                                                                                                                                                  |
| `result_path` | `path` | Existing directory | Directory where all outputs will be written.                                                                                                                                                                                                                                             |
| `camera_regex` | `dict[str,str]<band>` | Regular expressions | Maps sensor identifiers to regular expressions used to identify cameras from filenames. Must contain exactly one group targeting the `band_identifier`. Example: `.*?(C760).*?\.tif$`                                                                                                    |
| `datatake_regex` | `str` | Regular expression | Regular expression used to extract the datatake identifier from image filenames. Must contain exactly one group targeting the image `pair_identifier`.  Note: `pair_identifier` must be convertible to integer if `registration_params.protect_correspondences_in_close_images` is used. |

---

## `sensor_calibration_config`

| Parameter | Type | Valid Values | Description |
|-----------|------|--------------|-------------|
| `sensor_calibration_config` | `path` | YAML file | Path to the sensor calibration configuration file (`sensor_calib.yaml`). If not an absolute path, assumes same dir as config.yaml. |

---

## `preprocessing_params`

| Parameter | Type | Valid Values                 | Description                                                                                                                                                                                                                                     |
|-----------|------|------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `load_data` | `bool` | `true`, `false`              | Load previously preprocessed data instead of recomputing.                                                                                                                                                                                       |
| `load_features` | `bool` | `true`, `false`              | Load previously saved feature descriptors.                                                                                                                                                                                                      |
| `write` | `bool` | `true`, `false`              | Save preprocessing outputs to disk.                                                                                                                                                                                                             |
| `write_nonmatched` | `bool` | `true`, `false`              | Save nonmatched preprocessing outputs to disk. |
| `keep_data_in_memory` | `bool` | `true`, `false`              | Keep intermediate data in memory to reduce disk I/O.                                                                                                                                                                                            |
| `pairing_ransac_residual_threshold` | `float` | \> 0                         | Maximum reprojection error (pixels) used by RANSAC during image pairing.                                                                                                                                                                        |
| `pairing_min_samples` | `int` | \> 8                         | Minimum number of feature correspondences required to estimate a transform between image pairs.                                                                                                                                                 |
| `pairing_transform_type` | `str` | `affine`, `projective`, `epipolar`, `roma` | Geometric transform model used for channel pairing. `epipolar` runs a projective pass followed by an iterative epipolar rectification (requires `KMat` in `sensor_calib.yaml`). `roma` activates the learned dense matcher (see `roma_params`). |
| `pairing_interpolation_method` | `str` | `nearest`, `linear`, `cubic` | Interpolation method used during image warping in channel matching.                                                                                                                                                                             |
| `pairing_master_band` | `str` | `Rad757`, `Rad760` | Spectral band used as the reference during channel matching.                                                                                                                                                                                    |
| `pairing_optical_flow_refinement` | `str` | `null`, `farneback` | Optional optical flow refinement after geometric matching, applied on CLAHE-normalized channels; the slave band is warped onto the master band. Only `farneback` is implemented. |
| `pairing_motion_blur_estimation` | `bool` | `true`, `false` | Estimate patch-wise motion blur from the aligned pair by fitting a sub-pixel linear motion kernel, and blur the sharp channel so both channels share the same effective PSF. The estimated length/angle fields are written to `MOTION_BLUR/` as two-channel arrays `[length_px, angle_deg]`. |
| `pairing_depth_estimation` | `bool` | `true`, `false`              | Estimate depth from estimated channel displacement |
| `pairing_pad_aligned_channels` | `bool` | `true`, `false` | Pad the paired channels back to the original frame with `NaN` borders instead of keeping the cropped valid overlap. Sensor masks (`mask` in `sensor_calib.yaml`) are applied in the corresponding coordinate frame. |
| `radiance_blur_config` | `dict[str,dict]<band>` | `null` or per-band blur config | Blur applied independently to each spectral band after radiometric calibration and before any matching, to equalize the different noise levels and motion-blur strengths of the two channels. Per-band structure: `{'method': 'gaussian', 'sigma': <float>}` or `{'method': 'bilateral', 'd': <int>, 'sigmaColor': <float>, 'sigmaSpace': <float>, 'borderType': <cv2 border flag>}`. `null` disables the band. |
| `radiance_gaussian_blur` | `dict[str,float]<band>` | `null` or positive number | **Deprecated.** Gaussian blur (σ) per band. Kept for backward compatibility: converted internally into a `radiance_blur_config` with `method: gaussian`. Ignored when `radiance_blur_config` is set. |
| `sif_computation_method` | `str` | `fld` | SIF retrieval method. |

---

## `roma_params`

Only used when `preprocessing_params.pairing_transform_type: 'roma'`.

| Parameter | Type | Valid Values | Description |
|-----------|------|--------------|-------------|
| `ckpt` | `path` | `.ckpt` file, directory, or `null` | Fine-tuned PyTorch-Lightning checkpoint. A directory is resolved to its `last.ckpt` (or the newest checkpoint). If `null`, the unmodified pre-trained `roma_outdoor` model is used. The hyper-parameters stored in the checkpoint define the model architecture. |
| *(model overrides)* | varies | see `model` in the Fine-tuning Configuration | Any model option may be overridden directly under `roma_params` (e.g. `clahe: 3.0`, `tile_size: 1024`, `symmetric: true`). Explicit configuration wins over the checkpoint's stored hyper-parameters. |

---

## `registration_params`

| Parameter                                 | Type | Valid Values  | Description                                                                                                                                                                                       |
|-------------------------------------------|------|---------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `load`                                    | `bool` | `true`, `false` | Load previously computed registrations.                                                                                                                                                           |
| `write`                                   | `bool` | `true`, `false` | Save registration results.                                                                                                                                                                        |
| `min_movement`                            | `float` |  $\geq$ 0, null | Minimum estimated movement required before registering an image pair. With -1 the option is disabled.                                                                                             |
| `min_n_correspondences`                   | `int` | \> 0          | Minimum number of correspondences required for registration.                                                                                                                                      |
| `ransac_residual_threshold`               | `float` | \> 0          | RANSAC reprojection error threshold (pixels).                                                                                                                                                     |
| `n_features_trial`                        | `int` | \> 0          | Number of candidate features sampled during coarse matching.                                                                                                                                      |
| `protect_correspondences_in_close_images` | `int` | $\geq$ 0      | Minimum number of correspondences between close images, close being defined as having a difference in pair identifier smaller than `close_images_limit`. Note: `pair_identifier` must be integer. |
| `close_images_limit`                      | `int` | \> 0          | Maximum difference in `pair_identifier` for two images to be considered _close_                                                                                                                   |

---

## `alignment_params`

| Parameter | Type | Valid Values    | Description                                                                                                                                                                                                                                                         |
|-----------|------|-----------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `load` | `bool` | `true`, `false` | Load an existing alignment solution.                                                                                                                                                                                                                                |
| `write` | `bool` | `true`, `false` | Save alignment results.                                                                                                                                                                                                                                             |
| `n_outlier_removal` | `int` | \> 0            | Number of outlier removal iterations. Outlier removal is disabled with 0.                                                                                                                                                                                                                              |
| `manual_outlier_mode` | `bool` | `true`, `false` | Enable manual residual-based outlier removal.                                                                                                                                                                                                                       |
| `outlier_threshold` | `float` | \> 3            | Residual threshold used to classify outliers.                                                                                                                                                                                                                       |
| `n_points` | `int` | \> 0            | Maximum number of correspondences used per image pair. Note: `registration_params.min_n_correspondences` is the lower limit.  Note:  You should make sure that `registration_params.min_n_correspondences` <  `n_points` < `registration_params.n_features_trial`. |
| `resume_optimization` | `bool` | `true`, `false` | Resume optimization from an existing mosaic solution. Note: load must be false to activate this option.                                                                                                                                                             |
| `remove_disconnected_threshold` | `int` | \> 0 | Removes disconnected graph partitions if they cluster less than `remove_disconnected_threshold` images.|                                                                

### `alignment_params.optim_params`
SIFMap runs scipy.optimize.least_squares with `trf` and `lsmr`. Provide additional options or choose different methods and solvers.
Any parameter (or dictionary of parameters) that can be passed to scipy.optimize.least_squares is valid, including different least_squares methods.
Here we list the most relevant.

| Parameter                     | Type    | Valid Values               | Description                                                                                                                                                                                                                   |
|-------------------------------|---------|----------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `xtol`                        | `float` | \> 0, `null`               | Parameter convergence tolerance. See scipy.optimize.least\_squares documentation.                                                                                                                                             |
| `ftol`                        | `float` | \> 0, `null`               | Cost-function convergence tolerance. See scipy.optimize.least\_squares documentation.                                                                                                                                         |
| `gtol`                        | `float` | \> 0, `null`               | Optimality convergence tolerance. See scipy.optimize.least\_squares documentation. For typical SIFcam imagery, an optimality of ca. 5e3 is usually sufficient.                                                                |
| `max_nfev`                    | `int`   | \> 0, `null`               | Maximum number of optimizer function evaluations. See scipy.optimize.least\_squares documentation.                                                                                                                            |
| `tr_options`                  | `dict`  | Optimizer-supported values | Solver options. See scipy.optimize.least\_squares documentation.                                                                                                                                                              |
| `lsmr_maxiter`                | `str`   | \> 50, `null`              | SIFMap-specific option. Defines the maximum steps of the `lsmr` solver. See scipy.optimize.least\_squares documentation. Note: for typical SIFcam imagery and  `tr_solver="lsmr"`, `tr_options.maxiter` can be set to \< 300. |
| `lsmr_dynamic_maxiter_factor` | `str`   | \> 1, `null`               | SIFMap-specific option. Defines a growth factor of maxiter, applied before every outlier detection iteration (see `alignment_params.n_outlier_removal`). `null` deactivates dynamic growth.                                   |
| `lsmr_max_maxiter`            | `str`   | \> 50, `null`              | SIFMap-specific option. Defines an upper limit to the dynamical growth of `lsmr`'s `maxiter`.                                                                                                                                 |

---

## `feature_params`

| Parameter | Type | Valid Values                                     | Description |
|-----------|------|--------------------------------------------------|-------------|
| `n_SIFT_features_per_image` | `int` | \> 0                                             | Maximum number of SIFT features extracted per image. |
| `n_features_threshold` | `int` | \> 0                                             | Minimum acceptable number of detected SIFT features. |
| `feature_product` | `str` | `Rad757`, `Rad760`, `Refl757`, `Refl760`, `Fluo` | Image product used for feature extraction. |

---

## `parallel_params`

| Parameter | Type | Valid Values    | Description |
|-----------|------|-----------------|-------------|
| `do_parallel` | `bool` | `true`, `false` | Enable process-based parallelization. |
| `n_processes` | `int` | `null` or \> 0    | Number of worker processes (`null` uses all logical CPU cores). |
| `n_threads` | `int` | `null`  or \> 0    | Number of Numba threads (`null` uses all available threads). |

---

## `flann_params`

| Parameter | Type | Valid Values | Description |
|-----------|------|--------------|-------------|
| `trees` | `int` | \> 0         | Number of KD-trees used for indexing. |
| `checks` | `int` | \> 0         | Number of search checks. Larger values improve matching accuracy at the expense of runtime. |

---

## `vis_params`

| Parameter              | Type   | Valid Values                                                       | Description                                                                                                                                                                                                                                                                                           |
|------------------------|--------|--------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `interpolation_method` | `str`  | `nearest`, `linear`, `cubic`                                       | Interpolation method used when generating the output mosaic.                                                                                                                                                                                                                                          |
| `n_processes`          | `int`  | `null` or \> 0                                                     | Number of worker processes for the visualization(`null` uses all logical CPU cores). The memory footprint per worker is much larger than for other processing steps, such that a smaller number than the global`parallel_params.n_processes` must probably be chosen, depending on the available RAM. |
| `run`                  | `bool` | `true` or `false`                                                  | Whether to run visualization.                                                                                                                                                                                                                                                                         |
| `products`             | `list` | `SIF`, `Ref757`, `Ref760`                                          | Products to visualize.                                                                                                                                                                                                                                                                                |
| `aggregation_methods`  | `list` | `min`, `max`, `mean`, `median`, `closest`, `closest_dist_averaged` | Aggregation methods to visualize.                                                                                                                                                                                                                                                                     |

---

# Fine-tuning Configuration (`roma/config/`)

Hydra configuration groups for `python roma/train.py`: `data`, `model`, `training`, `paths`. Options not set in a
training config fall back to `training/default.yaml`, then to the defaults of `RoMaFinetuneModule.__init__`.

## `training`

| Parameter             | Type | Valid Values                              | Description                                                                                      |
|-----------------------|------|-------------------------------------------|--------------------------------------------------------------------------------------------------|
| `train_stage`         | `str` or `list[str]` | `'1'`, `'2'`, `'4'`, or a list            | Which `conv_refiner` stages are trainable; everything else is frozen.                            |
| `train_params`        | `list[str]` | --                                        | Define additional parameters to be finetuned.                                                    |
| `use_lora`            | `bool` | `true`, `false`                           | Inject low-rank adapters instead of staged training.                                             |
| `lora_cfg`            | `dict` | `r`, `alpha`, `dropout`, `target_modules` | LoRA hyper-parameters.                                                                           |
| `freeze_roma`         | `bool` | `true`, `false`                           | Freeze the matcher backbone entirely (blur head / channel generator only).                       |
| `lr`                  | `float` | > 0                                       | AdamW learning rate.                                                                             |
| `epochs`              | `int` | > 0                                       | Maximum number of epochs.                                                                        |
| `patience`            | `int` | > 0                                       | Early-stopping patience on `val/loss`.                                                           |
| `min_delta`           | `float` | ≥ 0                                       | Minimum improvement on `val/loss` to reset early stopping.                                       |
| `grad_clip`           | `float` | > 0, `null`                               | Gradient-norm clipping.                                                                          |
| `amp_dtype`           | `str` | `float32`, `bfloat16`, `float16`          | Autocast dtype. `float32` is the stable choice through the warp/grid-sample chain.               |
| `cycle_weight`        | `float` | ≥ 0                                       | Weight of the round-trip term. Inert when `loss.loss_bidirectional` is false.                    |
| `cert_floor`          | `float` | 0–1                                       | Mean-certainty floor enforced by the certainty penalty.                                          |
| `cert_reg_weight`     | `float` | ≥ 0                                       | Weight of the certainty penalty.                                                                 |
| `val_every`           | `int` | > 0                                       | Validation frequency in epochs.                                                                  |
| `save_top_k`          | `int` | > 0                                       | Number of best checkpoints kept (`last.ckpt` is always written).                                 |
| `save_every_n_epochs` | `int` | > 0                                       | Checkpoint frequency in epochs.                                                                  |
| `mlflow_experiment`   | `str` | --                                        | MLflow experiment name and checkpoint sub-directory.                                             |
| `accelerator`         | `str` | `null`, `gpu`, `cpu`                      | Device selection; `null` auto-detects.                                                           |
| `init_from`           | `path` | `.ckpt` or `null`                         | Warm start from a checkpoint whose architecture may differ; missing keys stay at initialization. |
| `resume_from`         | `path` | `.ckpt` or `null`                         | Resume the exact same run, including optimizer state.                                            |

## `training.loss`

| Parameter | Type | Valid Values | Description |
|-----------|------|--------------|-------------|
| `loss_bidirectional` | `bool` | `true`, `false` | Whether the reverse pass `B → A` runs. `true` adds the symmetric and cycle terms and constrains the flow to be invertible; `false` halves compute and memory but disables `cycle_weight`, `cert_supervision: cycle`, `multi_scale` and `w_gen_cons`. |
| `loss_type` | `str` | `pixel`, `gradient`, `blur_robust`, `ssim`, `mixed` | Comparison function. All variants are weighted by the detached certainty map and evaluated on the original channel only. `mixed` sums the components with a strictly positive weight. |
| `norm_mode` | `str` | `global`, `local`, `none` | Normalization applied before comparison: one mean/std per image, a local box estimate, or none. |
| `local_norm_window` | `int` | > 0 | Box size (pixels) of the local normalization. |
| `blur_sigma` | `float` | > 0 | Common Gaussian σ used by `blur_robust`. |
| `gradient_kernel` | `int` | `3`, `5` | Sobel (3) or Scharr (5) for the gradient term. |
| `ssim_window` | `int` | odd > 1 | Window size of the SSIM term. |
| `w_pixel` | `float` | ≥ 0 | Weight of the certainty-weighted MSE. |
| `w_gradient` | `float` | ≥ 0 | Weight of the L1 term on gradient magnitude. |
| `w_ssim` | `float` | ≥ 0 | Weight of the `1 − SSIM` term. |
| `w_blur` | `float` | ≥ 0 | Weight of the blur-robust term. |
| `w_blur_reg` | `float` | ≥ 0 | Penalty on mean predicted blur length; prevents the blur head from absorbing the flow offset. |
| `w_blur_sm_reg` | `float` | ≥ 0 | Total-variation penalty on the predicted blur length and angle fields. |
| `cert_supervision` | `str` | `floor`, `cycle`, `both`, `none` | Counterweight against the degenerate zero-certainty solution. `cycle` and `both` require `loss_bidirectional: true`. |
| `multi_scale` | `bool` | `true`, `false` | Add a low-resolution pixel term. Requires `loss_bidirectional: true`. |
| `coarse_scale` | `int` | > 1 | Downsampling factor of the coarse term. |
| `channel_gen_loss` | `bool` | `true`, `false` | Include the channel generator in the objective (relevant for `channel_mode: additive`). |
| `w_gen_cons` | `float` | ≥ 0 | Enforces that generated channels transform consistently under the estimated flow. Requires `loss_bidirectional: true`. |
| `w_gen_var` | `float` | ≥ 0 | Anti-collapse variance floor plus cross-channel decorrelation for the generator. |
| `gen_var_floor` | `float` | > 0 | Per-channel spatial standard-deviation floor. |

## `model`

| Parameter | Type | Valid Values | Description |
|-----------|------|--------------|-------------|
| `coarse_res` | `int` | > 0 | Coarse matcher resolution. |
| `upsample_size` | `int` | > 0 | Refiner/upsampling resolution; dominates GPU memory. |
| `clahe` | `bool` or `float` | `true`, `false`, clip limit | Contrast-limited histogram equalization of the uint8 rendering fed to the matcher. |
| `symmetric` | `bool` | `true`, `false` | Estimate both flow directions in one pass; roughly doubles the forward cost. |
| `on_matched` | `bool` | `true`, `false` | Train on `RADIANCE/` (`true`) or `RADIANCE_nonmatched/` (`false`). Must match the inference setting. |
| `warp_mode` | `str` | `bilinear`, `bicubic` | Interpolation for flow upsampling and grid sampling. |
| `channel_mode` | `str` | `replicate`, `learned`, `additive` | How the grayscale radiance is expanded to the three channels expected by the backbone. |
| `gen_base_ch`, `gen_depth` | `int` | > 0 | Width and depth of the channel generator. |
| `gen_residual_scale` | `float` | ≥ 0 | Scaling of the additive generator residual. |
| `gen_target_only` | `bool` | `true`, `false` | Apply the generator to the target band only. |
| `blur_head` | `bool` | `true`, `false` | Instantiate the differentiable motion-blur head. |
| `blur_head_depth`, `blur_head_hidden` | `int` | > 0 | Blur-head capacity. |
| `blur_head_sigma` | `float` | ≥ 0 | In-head smoothing of the predicted blur field (angle-safe). |
| `max_blur` | `float` | > 0 | Upper bound on predicted blur length (pixels). |
| `max_omega` | `float` | > 0 | Upper bound on predicted rotation rate (global blur head). |

## `data`

| Parameter | Type | Valid Values | Description                                                                                                     |
|-----------|------|--------------|-----------------------------------------------------------------------------------------------------------------|
| `train_dir`, `val_dir` | `list[path]` | Flight directories | Relative to `paths.data_base_dir` or absolute.                                                                  |
| `cam760_regex`, `cam757_regex`, `datatake_regex` | `str` | Regular expressions | Pair reconstruction from file names, as in the main pipeline.                                                   |
| `master_band` | `str` | `Rad757`, `Rad760` | Reference band of each pair.                                                                                    |
| `divide_by` | `float` | > 0, `null` | Divisor applied when reading stored integer radiances. For default SIFMap configuration, should be set to 1000. |
| `batch_size` | `int` | > 0 | Pairs per training step.                                                                                        |
| `num_workers` | `int` | ≥ 0 | Dataloader workers.                                                                                             |
| `tile_size` | `int` | `null` or > 0 | Process frames tile-wise; flows are mapped back to global coordinates.                                          |
| `sharpness_top_k` | `int` | `null` or > 0 | Keep only the _k_ sharpest pairs (variance of the Laplacian on the 760 nm band).                                |
| `sharpness_min_pct` | `float` | `null` or 0–100 | Drop the dull _p_ percent of pairs.                                                                             |

## `paths`

| Parameter | Type | Valid Values | Description |
|-----------|------|--------------|-------------|
| `mlflow_uri` | `str` | URI or `null` | MLflow tracking server. |
| `out_dir` | `path` | Writable directory | Checkpoint root; `<out_dir>/<mlflow_experiment>/<run_id>/`. |
| `data_base_dir` | `path` | Directory | Prefix for relative entries of `data.train_dir` / `data.val_dir`. |

---

# Sensor Calibration Configuration (`sensor_calib.yaml`)

This file contains the sensor-specific calibration parameters used during radiometric correction, reflectance calibration, masking, and geometric processing.

## DNs to Radiance

| Parameter | Type | Valid Values | Description |
|-----------|------|--------------|-------------|
| `flat_field` | `dict[str,path]<band>` | One `.mat` or `.npy` file per sensor | Flat-field correction maps used to compensate for pixel-to-pixel sensitivity variations. |
| `radiance_calibration` | `path` | `.mat` or `.npy` file or `dict[str,float]<band>` | Radiometric calibration coefficients used to convert raw digital numbers to radiance.|
| `dark_acquisitions` | `path` | Existing directory | Directory containing dark-frame acquisitions for dark-current correction. |
| `integration_times.<band>` | `float` or `int` | \> 0         | Camera integration (exposure) time for each spectral band. Time unit must match the unit used for the gain in radiance\_calibration. |

---

## Camera Intrinsics

| Parameter | Type | Valid Values | Description |
|-----------|------|--------------|-------------|
| `KMat` | `arr` | Valid camera intrinsic matrix | Camera intrinsic matrix in the form `[[fx,0,cx],[0,fy,cy],[0,0,1]]`, where `fx` and `fy` are focal lengths (pixels) and `cx`, `cy` are the principal point coordinates. Note: SIFcam's focal length is 25 mm. Required for `pairing_transform_type: 'epipolar'`. |

---

## Reflectance Calibration / Atmospheric Correction

There are two supported iputs for the reflectance calibration:

| Parameter | Type | Valid Values | Description |
|-----------|------|--------------|-------------|
| `reflectance_calibration.<band>.reference` | `dict[str,float]` | Values between 0 and 1 | Certified reflectance values of the calibration panel. Note: the key names are irrelevant, but the entries must be ordered from largest to smallest.|
| `reflectance_calibration.<band>.panel_measurements` | `path` | `.mat` file | Measured calibration panel acquisition for the corresponding spectral band. Note: the entries must be ordered from largest to smallest.|


| Parameter | Type | Valid Values | Description |
|-----------|------|--------------|-------------|
| `reflectance_calibration.<band>` | `dict[str,arr]` | Values between 0 and 1 | Array for each band. First column: certified reflectance values of the calibration panel. Second column: measured calibration panel acquisition for the corresponding spectral band. Note: the rows must be ordered from largest to smallest.|

---

## Masks over the input

| Parameter | Type | Valid Values              | Description |
|-----------|------|---------------------------|-------------|
| `mask.<band>` | `dict` or `null` | `null` or mask definition | Optional exclusion mask applied to the specified spectral band. Note: the only currently supported mask definition is `point_mask`. |
| `point_mask.locs` | List of pixel coordinates | Image coordinates         | Centers of circular exclusion regions. |
| `point_mask.buffer` | `int` | \> 0                      | Radius (pixels) of each exclusion region. |

Masking is non-destructive: mask definitions are resolved into boolean maps and only turned into `NaN` at the end of the pairing stage. Coordinates are interpreted in the **original frame** when `pairing_pad_aligned_channels: true`, and in the **cropped overlap frame** otherwise.
