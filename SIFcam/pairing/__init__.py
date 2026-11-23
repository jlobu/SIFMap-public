# SPDX-FileCopyrightText: © 2025 Forschungszentrum Jülich GmbH
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Geometric pairing of 757/760 image pairs.

Handles: band matching (projective/affine/epipolar/roma),
optical flow refinement, motion blur estimation, post-align padding/masking.
"""

from SIFcam.pairing.pipeline import PairingPipeline
from SIFcam.pairing.bands import match_bands, warp
from SIFcam.pairing.optical_flow import refine_with_optical_flow
from SIFcam.pairing.motion_blur import model_SIFcam_motion_blur
from SIFcam.utils import pad_and_mask

__all__ = [
    'PairingPipeline',
    'match_bands', 'warp',
    'refine_with_optical_flow',
    'model_SIFcam_motion_blur',
]