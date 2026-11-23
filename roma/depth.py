import cv2
import numpy as np
from data.geometry import triangulate_depth

class DepthEstimator:
    def __init__(self, K, baseline_m, R=None):
        self.K = np.asarray(K, dtype=np.float64)
        self.R = np.eye(3) if R is None else np.asarray(R, dtype=np.float64)
        self.T = np.array([-baseline_m, 0.0, 0.0], dtype=np.float64).reshape(3, 1)

    def __call__(self, flow, H_inv, image_shape, **kw):
        pts1, pts2, valid = recover_correspondences(H_inv, flow, image_shape)
        depth, valid_d, pts3d = triangulate_depth(
            pts1, pts2, valid, self.K, self.K, self.R, self.T, **kw)
        return depth, valid_d, pts3d

def recover_correspondences(H, flow, image_shape):
    h, w = image_shape
    flow_px = flow.astype(np.float32).copy()
    flow_px[..., 0] *= w / 2.0          # RoMa grid spacing -> px (was (w-1)/2)
    flow_px[..., 1] *= h / 2.0

    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    points1 = np.stack([x, y], axis=-1)

    # residual lives on the A-frame grid -> perturb source, THEN project
    xp = x - flow_px[..., 0]            # flip sign if photometric test says so
    yp = y - flow_px[..., 1]
    p_h = np.stack([xp, yp, np.ones_like(xp)], axis=-1)
    pH = p_h @ np.asarray(H, np.float64).T

    z = pH[..., 2]
    valid_H = np.isfinite(pH).all(-1) & (np.abs(z) > 1e-8)
    xH = np.full((h, w), np.nan, np.float32)
    yH = np.full((h, w), np.nan, np.float32)
    xH[valid_H] = (pH[..., 0][valid_H] / z[valid_H]).astype(np.float32)
    yH[valid_H] = (pH[..., 1][valid_H] / z[valid_H]).astype(np.float32)
    points2 = np.stack([xH, yH], axis=-1)        # already H(p+flow), no add

    return points1, points2, valid_H


def flow_to_depth(flow, H_inv, K, baseline_m, R=None, image_shape=None):
    """flow: (H,W,2) displacement in normalized [-1,1] (RoMa output).
       H_inv: inverse of the stored PROJ_MAT (master→slave homography)."""
    shape = image_shape or flow.shape[:2]
    pts1, pts2, valid = recover_correspondences(H_inv, flow, shape)
    depth, valid_d, pts3d = triangulate_depth(
        pts1, pts2, valid, K, K,
        np.eye(3) if R is None else R,
        np.array([-baseline_m, 0.0, 0.0]).reshape(3, 1))
    #depth[~valid_d] = np.nan
    return depth
