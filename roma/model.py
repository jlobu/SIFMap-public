# roma/model.py

import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as L
from PIL import Image

import romatch.models.matcher as matcher_mod
from romatch import roma_outdoor
from romatch.utils.utils import get_tuple_transform_ops


# ─────────────────────────────────────────────────────────────────────────────
# Monkey-patch: ConvRefiner ohne use_custom_corr
# ─────────────────────────────────────────────────────────────────────────────

_orig_init = matcher_mod.ConvRefiner.__init__

def _patched_init(self, *args, **kwargs):
    kwargs["use_custom_corr"] = False
    _orig_init(self, *args, **kwargs)

matcher_mod.ConvRefiner.__init__ = _patched_init


# ─────────────────────────────────────────────────────────────────────────────
# Utility-Funktionen
# ─────────────────────────────────────────────────────────────────────────────

def bn_to_gn(module, groups=8):
    """BatchNorm2d -> InstanceNorm2d (affine) rekursiv."""
    for name, child in module.named_children():
        if isinstance(child, torch.nn.BatchNorm2d):
            setattr(module, name,
                    torch.nn.InstanceNorm2d(child.num_features, affine=True, eps=child.eps))
        else:
            bn_to_gn(child, groups)


def freeze_bn(module):
    """BatchNorm-Layer auf eval + running stats fixieren."""
    for m in module.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()
            m.track_running_stats = False
            m.momentum = 0.0
    return module

    def merge_flow_tiles(flows, tiles_per_side, tile_size, full_size):
        """flows: list of (H,W,2) per tile. Merge channel-wise."""
        return np.stack([
            merge_tiles_to_image([f[..., c] for f in flows],
                                 tiles_per_side, tile_size, full_size)
            for c in range(flows[0].shape[-1])
        ], axis=-1)

    # roma/model.py  (or wherever merge_tiles_to_image is expected to live)
    def _tile_grid(tiles_per_side):
        """(tps*tps, 2) row-major (row, col) offsets."""
        return [(r, c) for r in range(tiles_per_side) for c in range(tiles_per_side)]

    def merge_tiles_to_image(tiles, tiles_per_side, tile_size, full_size):
        """Reassemble a list of 2D tiles into the full image.

        tiles:      list of (tile_size, tile_size) arrays, row-major order.
        full_size:  (H, W) of the original image.
        Overlapping tiles are averaged; non-overlapping tiles pass through.
        """
        H, W = full_size
        acc = np.zeros((H, W), dtype=np.float64)
        cnt = np.zeros((H, W), dtype=np.float64)

        for (r, c), tile in zip(_tile_grid(tiles_per_side), tiles):
            y0, x0 = r * tile_size, c * tile_size
            th, tw = tile.shape[:2]
            y1, x1 = min(y0 + th, H), min(x0 + tw, W)
            patch = tile[:y1 - y0, :x1 - x0]
            finite = np.isfinite(patch)
            acc[y0:y1, x0:x1] += np.where(finite, patch, 0.0)
            cnt[y0:y1, x0:x1] += finite
        out = acc / np.where(cnt > 0, cnt, 1.0)
        out[cnt == 0] = np.nan
        return out.astype(np.float32)

    def merge_blur_tiles(blur_dicts, tiles_per_side, tile_size, full_size):
        """Merge per-tile {'blur_len','blur_ang'} into full-res tensors.

        length → arithmetic mean; angle → wrap-safe mean via double-angle
        (period pi), identical to the smoothing logic in BlurHead.
        Returns a dict with the same keys, shaped (1, 1, H, W).
        """
        import torch
        H, W = full_size
        len_acc = np.zeros((H, W), dtype=np.float64)
        cos_acc = np.zeros((H, W), dtype=np.float64)
        sin_acc = np.zeros((H, W), dtype=np.float64)
        cnt = np.zeros((H, W), dtype=np.float64)

        for (r, c), b in zip(_tile_grid(tiles_per_side), blur_dicts):
            if b is None or b.get('blur_len') is None:
                continue
            L = b['blur_len'].detach().float().cpu().numpy().squeeze()  # (h, w)
            A = b['blur_ang'].detach().float().cpu().numpy().squeeze()
            y0, x0 = r * tile_size, c * tile_size
            th, tw = L.shape[:2]
            y1, x1 = min(y0 + th, H), min(x0 + tw, W)
            Lp, Ap = L[:y1 - y0, :x0 + (x1 - x0) - x0], A[:y1 - y0, :x1 - x0]
            finite = np.isfinite(Lp)
            len_acc[y0:y1, x0:x1] += np.where(finite, Lp, 0.0)
            cos_acc[y0:y1, x0:x1] += np.where(finite, np.cos(2 * Ap), 0.0)
            sin_acc[y0:y1, x0:x1] += np.where(finite, np.sin(2 * Ap), 0.0)
            cnt[y0:y1, x0:x1] += finite

        safe = np.where(cnt > 0, cnt, 1.0)
        length = (len_acc / safe)
        angle = 0.5 * np.arctan2(sin_acc / safe, cos_acc / safe)
        angle = (angle + 2 * np.pi) % np.pi

        length = np.where(cnt > 0, length, 0.0)
        angle = np.where(cnt > 0, angle, 0.0)

        to_t = lambda a: torch.from_numpy(a).view(1, 1, H, W)
        return {'blur_len': to_t(length), 'blur_ang': to_t(angle)}


class ChannelGenerator(nn.Module):
    """
    Maps 1-channel grayscale → 2 auxiliary channels.
    Lightweight U-Net; output is concatenated with the original → 3ch for DINOv2.
    """
    def __init__(self, base_ch=32, depth=4, out_ch=2):
        super().__init__()
        self.depth = depth

        # Encoder
        self.enc = nn.ModuleList()
        ch_in = 1
        for i in range(depth):
            ch_out = base_ch * (2 ** i)
            self.enc.append(nn.Sequential(
                nn.Conv2d(ch_in, ch_out, 3, padding=1),
                nn.GroupNorm(8, ch_out),
                nn.GELU(),
                nn.Conv2d(ch_out, ch_out, 3, padding=1),
                nn.GroupNorm(8, ch_out),
                nn.GELU(),
            ))
            ch_in = ch_out

        # Bottleneck
        bottleneck_ch = ch_in * 2
        self.bottleneck = nn.Sequential(
            nn.Conv2d(ch_in, bottleneck_ch, 3, padding=1),
            nn.GroupNorm(8, bottleneck_ch),
            nn.GELU(),
        )

        # Decoder — use bottleneck_ch as the starting ch_in
        self.dec = nn.ModuleList()
        ch_in = bottleneck_ch  # ← this was missing
        for i in range(depth - 1, -1, -1):
            ch_out = base_ch * (2 ** i)
            self.dec.append(nn.Sequential(
                nn.Conv2d(ch_in + ch_out, ch_out, 3, padding=1),
                nn.GroupNorm(8, ch_out),
                nn.GELU(),
            ))
            ch_in = ch_out

        # Head: 2 output channels, tanh → [-1, 1] to match DINOv2 normalization
        self.head = nn.Sequential(
            nn.Conv2d(base_ch, base_ch, out_ch, padding=1),
            nn.GELU(),
            nn.Conv2d(base_ch, 2, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        """x: (B, 1, H, W) normalized grayscale → (B, 2, H, W)"""
        input_size = x.shape[-2:]

        skips = []
        for enc_block in self.enc:
            x = enc_block(x)
            skips.append(x)
            x = F.avg_pool2d(x, 2)

        x = self.bottleneck(x)

        for dec_block, skip in zip(self.dec, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
            x = dec_block(x)

        x = self.head(x)

        # Guarantee exact spatial dimensions
        if x.shape[-2:] != input_size:
            x = F.interpolate(
                x,
                size=input_size,
                mode="bilinear",
                align_corners=False,
            )

        return x


def _pos_channels(freqs):
    return 2 + 4 * freqs

def _gaussian_kernel1d(sigma, device, dtype):
    radius = int(3 * sigma + 0.5)
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return (g / g.sum()), radius

class BlurHead(nn.Module):
    """
    Input: concat([A_gray, B_prime_gray, flow_x, flow_y]) = 4 Kanäle.
    Output: (length, angle) Maps, differentiable.
    use_pos_enc=True → hängt intern eine Positionskodierung an den Input an.
    """
    def __init__(self, in_ch=4, depth=2, hidden=64, max_len=10.0, use_pos_enc=False, pos_freqs=64, 
                 smooth_sigma=0, init_length_bias=-2.0, init_angle_bias=2.0):
        super().__init__()
        self.max_len = max_len
        self.smooth_sigma = smooth_sigma
        self.use_pos_enc = use_pos_enc
        self.pos_freqs = pos_freqs
        in_ch_full = in_ch + (_pos_channels(pos_freqs) if use_pos_enc else 0)
        
        def layer(dim):
            return nn.Sequential(nn.Conv2d(dim, hidden, 3, padding=1),
                                 nn.GroupNorm(8, hidden), nn.GELU())
        self.net = nn.Sequential(layer(in_ch_full),
                                 *[layer(hidden) for _ in range(depth)],
                                 nn.Conv2d(hidden, 3, 1),
                                )
        # Start ohne Blur: length = max_len*sigmoid(-12) ≈ 0, angle = atan2(0, +) = 0
        with torch.no_grad():
            self.net[-1].bias[0] = init_length_bias   # → sigmoid ≈ 0  → length ≈ 0
            self.net[-1].bias[1] = 0.0                # raw_y = 0
            self.net[-1].bias[2] = init_angle_bias    # raw_x > 0 → atan2(0,+) = 0

    def _position_encoding(self, B, H, W, device, dtype):
        """(B, pos_dim, H, W) in [-1,1]. freqs=0 → [x,y]; freqs=k → +sin/cos(2^i·pi·x/y)."""
        ys = torch.linspace(-1, 1, H, device=device, dtype=dtype)
        xs = torch.linspace(-1, 1, W, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        pos = [xx[None], yy[None]]
        for i in range(self.pos_freqs):
            f = (2 ** i) * torch.pi
            pos += [torch.sin(f * xx)[None], torch.cos(f * xx)[None],
                    torch.sin(f * yy)[None], torch.cos(f * yy)[None]]
        pos = torch.cat(pos, dim=0)                      # (pos_dim,H,W)
        return pos.unsqueeze(0).expand(B, -1, H, W).contiguous()

    def forward(self, x, *args, **kwargs):
        if self.use_pos_enc:
            B, _, H, W = x.shape
            x = torch.cat([x, self._position_encoding(B, H, W, x.device, x.dtype)], dim=1)
        raw = self.net(x)
        length = self.max_len * torch.sigmoid(raw[:, 0:1])
        angle = torch.atan2(raw[:, 1:2], raw[:, 2:3])
        angle = (angle + 2 * torch.pi) % torch.pi

        if self.smooth_sigma > 0:
            length = self._smooth_field(length, self.smooth_sigma, "length")
            angle = self._smooth_field(angle, self.smooth_sigma, "angle")

        return length, angle

    def _smooth_field(self, field, sigma, mode):
        """
        Differentiable Gauss-Glättung. mode='length' direkt,
        mode='angle' wrap-safe über doppelte Winkel (Periode pi).
        """
        if sigma <= 0:
            return field
        g, r = _gaussian_kernel1d(sigma, field.device, field.dtype)
        pad = (r, r, r, r)

        def blur(x):
            x = F.pad(x, (r, r, 0, 0), mode="replicate")
            x = F.conv2d(x, g.view(1, 1, 1, -1))
            x = F.pad(x, (0, 0, r, r), mode="replicate")
            x = F.conv2d(x, g.view(1, 1, -1, 1))
            return x

        if mode == "length":
            return blur(field)
        # angle: über doppelte Winkel mitteln, dann zurück
        cos = blur(torch.cos(2 * field))
        sin = blur(torch.sin(2 * field))
        ang = 0.5 * torch.atan2(sin, cos)
        return (ang + 2 * torch.pi) % torch.pi


def make_rgb(gray, generator):
    """
    gray: (B, 1, H, W) in [0, 1] or normalized
    Returns (B, 3, H, W) ready for DINOv2.
    """
    aux = generator(gray)  # (B, 2, H, W)
    return torch.cat([gray, aux], dim=1)


def make_rgb_residual(gray, generator, scale=1.0):
    """
    gray: (B,1,H,W). Basis = gray verdreifacht.
    Generator schätzt 2-Kanal-Residual, addiert nur auf Kanäle 1 und 2.
    Kanal 0 bleibt das reine Graubild. Bei res≈0 → [gray,gray,gray] (= replicate).
    Returns (B,3,H,W).
    """
    base = gray.repeat(1, 3, 1, 1)
    res = generator(gray)                       # (B,2,H,W)
    return base + scale * F.pad(res, (0, 0, 0, 0, 1, 0))   # 0 voran → auf Kanäle 1,2


# ─────────────────────────────────────────────────────────────────────────────
# Forward mit Gradient
# ─────────────────────────────────────────────────────────────────────────────

def match_with_grad(roma_model, im_A_t, im_B_t, device,
                    symmetric=False, im_A_up=None, im_B_up=None, warp_mode='bilinear'):
    """RoMa-Forward mit Gradient-Fluss. Gibt (warp, certainty) zurück."""
    roma_model.train(False)

    if im_A_t.ndim == 3:
        im_A_t = im_A_t[None]
        im_B_t = im_B_t[None]
        if im_A_up is not None:
            im_A_up, im_B_up = im_A_up[None], im_B_up[None]

    hs, ws = roma_model.h_resized, roma_model.w_resized
    scale_factor = math.sqrt(hs * ws / (560 ** 2))

    batch = {"im_A": im_A_t.to(device), "im_B": im_B_t.to(device)}
    finest_scale = 1

    if symmetric:
        corresps = roma_model.forward_symmetric(batch, scale_factor=scale_factor)
    else:
        corresps = roma_model(batch, batched=True, scale_factor=scale_factor)

    if roma_model.upsample_preds:
        hs, ws = roma_model.upsample_res

    low_res_certainty = 0
    if roma_model.attenuate_cert:
        low_res_certainty = F.interpolate(
            corresps[16]["certainty"], size=(hs, ws),
            align_corners=False, mode=warp_mode,
        )
        low_res_certainty = 0.5 * low_res_certainty * (low_res_certainty < 0)

    finest_corresps = corresps[finest_scale]

    if roma_model.upsample_preds:
        assert im_A_up is not None and im_B_up is not None
        batch = {"im_A": im_A_up.to(device), "im_B": im_B_up.to(device),
                 "corresps": finest_corresps}
        scale_factor = math.sqrt(
            roma_model.upsample_res[0] * roma_model.upsample_res[1] / (560 ** 2))
        if symmetric:
            corresps = roma_model.forward_symmetric(
                batch, upsample=True, batched=True, scale_factor=scale_factor)
        else:
            corresps = roma_model(
                batch, batched=True, upsample=True, scale_factor=scale_factor)

    im_A_to_im_B = corresps[finest_scale]["flow"]
    certainty = corresps[finest_scale]["certainty"] - (
        low_res_certainty if roma_model.attenuate_cert else 0)

    if finest_scale != 1:
        im_A_to_im_B = F.interpolate(
            im_A_to_im_B, size=(hs, ws), align_corners=False, mode=warp_mode)
        certainty = F.interpolate(
            certainty, size=(hs, ws), align_corners=False, mode=warp_mode)

    certainty = certainty.sigmoid()

    b, h, w = im_A_to_im_B.shape[0], hs, ws
    im_A_coords = torch.meshgrid(
        torch.linspace(-1 + 1 / h, 1 - 1 / h, h, device=device),
        torch.linspace(-1 + 1 / w, 1 - 1 / w, w, device=device),
        indexing="ij",
    )
    im_A_coords = torch.stack((im_A_coords[1], im_A_coords[0]), dim=-1)[None].expand(b, h, w, 2)
    warp = torch.cat((im_A_coords, im_A_to_im_B.permute(0, 2, 3, 1)), dim=-1)

    if symmetric:
        A_to_B, B_to_A = warp.chunk(2)
        certainty_A, certainty_B = certainty.chunk(2)
        warp = torch.cat((A_to_B, B_to_A), dim=2)
        certainty = torch.cat((certainty_A, certainty_B), dim=3)

    return warp, certainty[:, 0]


def _cosine_weight_map(size):
    """Cosine-Bell, 0 an den Rändern (identisch zu create_weight_map)."""
    yy, xx = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size))
    r = np.sqrt(xx ** 2 + yy ** 2)
    m = np.zeros((size, size), dtype=np.float32)
    valid = r <= 1.0
    m[valid] = (1.0 + np.cos(np.pi * r[valid])) / 2.0
    return m


def extract_blur_map(blur_len, blur_ang, ref_orig=None, size=None,
                     warp_mode="bilinear"):
    """
    Differentiable (torch-only) Version. Gibt (B,2,H,W) ODER (2,H,W) zurück,
    [0]=length px, [1]=angle deg [0,180). Gradient fließt zu blur_len/blur_ang.

    blur_len: (B,1,H_net,W_net) px   (torch)
    blur_ang: (B,1,H_net,W_net) radiant [0, pi)
    """
    if size is None:
        if ref_orig is None:
            raise ValueError("extract_blur_map braucht `size` oder `ref_orig`.")
        size = tuple(ref_orig.shape[-2:])
    H, W = size

    map_length = F.interpolate(blur_len, size=(H, W),
                               mode=warp_mode, align_corners=False)
    cos = F.interpolate(torch.cos(2 * blur_ang), size=(H, W),
                        mode=warp_mode, align_corners=False)
    sin = F.interpolate(torch.sin(2 * blur_ang), size=(H, W),
                        mode=warp_mode, align_corners=False)
    map_angle = torch.rad2deg(torch.atan2(sin, cos))
    map_angle = (map_angle + 360) % 180

    map_length = map_length[:, 0]   # (B,H,W)
    map_angle = map_angle[:, 0]
    out = torch.stack((map_length, map_angle), dim=1)   # (B,2,H,W)

    if out.shape[0] == 1:
        return out[0]
    return out


def apply_motion_kernel(img, map_length, map_angle_deg,
                        block_step=8, max_len=15.0, min_len=0.2,
                        device="cuda"):
    """
    Differentiable Patchwise-Motion-Blur.
    Kernel pro Block geschätzt, Faltung PRO PIXEL (stride=1) →
    kein Block-Mosaik/Box-Blur, blur_len steuert die Stärke.
    """
    dev = torch.device(device)
    training = torch.is_grad_enabled() and torch.is_tensor(img) and img.requires_grad

    if not torch.is_tensor(img):
        img_t = torch.from_numpy(np.nan_to_num(img.astype(np.float32), nan=0.0)).to(dev)
        valid_t = torch.from_numpy(np.isfinite(img).astype(np.float32)).to(dev)
        len_t = torch.from_numpy(np.asarray(map_length, dtype=np.float32)).to(dev)
        ang_t = torch.from_numpy(np.deg2rad(np.asarray(map_angle_deg, dtype=np.float32))).to(dev)
    else:
        img_t = img.to(dev)
        valid_t = torch.isfinite(img).to(dev).float()
        len_t = map_length.to(dev)
        ang_t = torch.deg2rad(map_angle_deg.to(dev))

    if len_t.dim() == 4: len_t = len_t.squeeze(1)
    if ang_t.dim() == 4: ang_t = ang_t.squeeze(1)
    if len_t.dim() == 2: len_t = len_t[None]
    if ang_t.dim() == 2: ang_t = ang_t[None]
    if img_t.dim() == 3:
        img_t = img_t[None]; valid_t = valid_t[None]

    B, C, h, w = img_t.shape
    bs = block_step
    hb, wb = (h + bs - 1) // bs, (w + bs - 1) // bs

    # 1. Kernel-PARAMETER pro Block (avg_pool, differentiable)
    padv = (0, wb * bs - w, 0, hb * bs - h)
    avg_len = F.avg_pool2d(F.pad(len_t[:, None], padv), bs, stride=bs)[:, 0]
    cos_a = F.avg_pool2d(F.pad(torch.cos(2 * ang_t)[:, None], padv), bs, stride=bs)
    sin_a = F.avg_pool2d(F.pad(torch.sin(2 * ang_t)[:, None], padv), bs, stride=bs)
    avg_ang = (0.5 * torch.atan2(sin_a, cos_a) + 2 * torch.pi) % torch.pi
    avg_len = avg_len.clamp(max=max_len)

    # 2. EIN festes k_size pro Bild (nur Raster)
    with torch.no_grad():
        max_est_len = float(avg_len.nan_to_num(0.0).max())

    if not np.isfinite(max_est_len) or max_est_len < 1.0:
        max_est_len = 1.0

    if max_est_len < 1.0: max_est_len = 1.0
    k_size = int(np.ceil(max_est_len * 1.5)) + 4
    if k_size % 2 == 0: k_size += 1
    k_size = min(k_size, int(2 * max_len) + 3)
    if k_size % 2 == 0: k_size += 1
    pad = k_size // 2
    
    # 3. Kernel pro Block
    K = motion_kernel(avg_len.reshape(B * hb * wb),
                      avg_ang.reshape(B * hb * wb), k_size=k_size)[:, 0]   # (Lb,k,k)

    # 4. Block-Kernel → PRO PIXEL expandieren (nearest)
    K_pix = K.reshape(B, hb, wb, k_size, k_size) \
             .permute(0, 3, 4, 1, 2) \
             .contiguous()                                   # (B,k,m,hb,wb)
    K_pix = F.interpolate(
        K_pix.reshape(B * k_size * k_size, 1, hb, wb),
        size=(h, w), mode="nearest")                         # (B*k*m, 1, h, w)
    K_pix = K_pix.reshape(B, k_size, k_size, h, w).contiguous()   # (B,k,m,h,w)
    K_pix = K_pix.reshape(B, k_size, k_size, h * w)              # (B,k,m,HW)

    # 5. Faltung PRO PIXEL (unfold stride=1)
    img_p = F.pad(img_t, (pad, pad, pad, pad), mode="reflect")
    patches = F.unfold(img_p, k_size, stride=1)
    patches = patches.reshape(B, C, k_size, k_size, h * w).contiguous()   # (B,C,k,m,HW)

    out = torch.einsum('bckml,bkml->bcl', patches, K_pix)     # (B,C,HW)
    out = out.reshape(B, C, h, w)

    # 6. min_len-Fallback
    with torch.no_grad():
        do_blur = (avg_len.reshape(B, hb, wb) >= min_len).float()
    #do_blur = F.interpolate(do_blur[:, None], size=(h, w), mode="nearest")   # (B,1,H,W)
    #out = do_blur * out + (1 - do_blur) * img_t

    # 7. NaN nur in Inferenz
    if not training:
        out = torch.where(valid_t > 0.5, out, torch.full_like(out, float('nan')))
        if not torch.is_tensor(img):
            return out.cpu().numpy().astype(np.float32)
    return out


def motion_kernel(length, angle, k_size=31, n_samples=32):
    """
    length: (B,) px, angle: (B,) radiant [0, pi).
    returns: (B, 1, k, k) normalisierter Linien-Kernel, differentiable
    über length und angle (via cos/sin der Sample-Positionen).
    """
    B = length.shape[0]
    dev = length.device
    center = (k_size - 1) / 2.0
    t = torch.linspace(-0.5, 0.5, n_samples, device=dev).view(1, n_samples)

    L = length.view(B, 1)
    A = angle.view(B, 1)
    xs = center + L * torch.cos(A) * t            # differentiable in L, A
    ys = center + L * torch.sin(A) * t

    x0 = xs.floor(); y0 = ys.floor()
    dx = xs - x0; dy = ys - y0                    # Gradient über fraktionalen Anteil
    x0i = x0.long(); y0i = y0.long()

    K = torch.zeros(B, k_size, k_size, device=dev, dtype=length.dtype)
    idx = torch.arange(k_size, device=dev)

    for (iy_off, wy) in [(0, 1 - dy), (1, dy)]:
        for (ix_off, wx) in [(0, 1 - dx), (1, dx)]:
            iy = y0i + iy_off; ix = x0i + ix_off
            valid = (iy >= 0) & (iy < k_size) & (ix >= 0) & (ix < k_size)
            w = (wx * wy) * valid.to(length.dtype)
            iy_c = iy.clamp(0, k_size - 1)
            ix_c = ix.clamp(0, k_size - 1)
            oy = (iy_c.view(B, n_samples, 1) == idx.view(1, 1, k_size)).to(length.dtype)
            ox = (ix_c.view(B, n_samples, 1) == idx.view(1, 1, k_size)).to(length.dtype)
            K += torch.einsum('bnj,bnk,bn->bjk', oy, ox, w)

    K = K / K.sum(dim=(1, 2), keepdim=True).clamp(min=1e-6)
    return K.view(B, 1, k_size, k_size)


# ─────────────────────────────────────────────────────────────────────────────
# Loss-Hilfsfunktionen
# ─────────────────────────────────────────────────────────────────────────────

def _local_norm(x: torch.Tensor, window: int = 32) -> torch.Tensor:
    """Räumlich variierende Mittelwert/Std-Normalisierung (erwartet 1 Kanal).
    Asymmetrisches Padding, damit Ausgabegröße == Eingabegröße (odd UND even window)."""
    if x.dim() == 3:
        x = x.unsqueeze(0)
    pad = window // 2
    pad_total = window - 1                 # H + pad_total - window + 1 = H
    pad_left, pad_right = pad, pad_total - pad   # asymmetrisch -> exakt H
    x_pad = F.pad(x, (pad_left, pad_right, pad_left, pad_right))
    k = torch.ones(1, 1, window, window, device=x.device, dtype=x.dtype) / (window ** 2)
    mu = F.conv2d(x_pad, k)                # kein padding mehr nötig
    var = F.conv2d(x_pad ** 2, k) - mu ** 2
    return (x - mu) / var.clamp(min=1e-4).sqrt()   # (B,1,H,W)


def _global_norm(x: torch.Tensor) -> torch.Tensor:
    """Globale Instance-Norm (Original-Verhalten)."""
    return (x - x.mean(dim=(1, 2, 3), keepdim=True)) / (
        x.std(dim=(1, 2, 3), keepdim=True) + 1e-6)

def _old_norm(x: torch.Tensor) -> torch.Tensor:
    """Globale Instance-Norm (Original-Verhalten)."""
    return (x - x.mean(dim=(1, 2), keepdim=True)) / (
        x.std(dim=(1, 2), keepdim=True) + 1e-6)

def _old2_norm(x: torch.Tensor) -> torch.Tensor:
    """Globale Instance-Norm (Original-Verhalten)."""
    return (x - x.mean(dim=(2, 3), keepdim=True)) / (
        x.std(dim=(2, 3), keepdim=True) + 1e-6)


def _gradient_l1(pred: torch.Tensor, target: torch.Tensor,
                 cert: torch.Tensor | None = None,
                 kernel_size: int = 3, warp_mode='bilinear') -> torch.Tensor:
    """L1 auf Sobel-Gradientenbetrag.
    Invariant gegen monotone Wert-Remapping (CLAHE) und additive Offsets."""
    if kernel_size == 3:
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                          dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3)
    else:  # 5x5 Scharr
        kx = torch.tensor([[-1, 0, 1], [-10, 0, 10], [-1, 0, 1]],
                          dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3).contiguous()

    def grad_mag(x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        gx = F.conv2d(x, kx, padding=1)
        gy = F.conv2d(x, ky, padding=1)
        return (gx ** 2 + gy ** 2 + 1e-8).sqrt()

    diff = (grad_mag(pred) - grad_mag(target)).abs()

    if cert is not None:
        if cert.dim() == 3:
            cert = cert.unsqueeze(1)
        if cert.shape[-2:] != diff.shape[-2:]:
            cert = F.interpolate(cert, size=diff.shape[-2:],
                                 mode=warp_mode, align_corners=False)
        return (cert * diff).sum() / (cert.sum() + 1e-6)
    return diff.mean()


def _ssim_loss(pred: torch.Tensor, target: torch.Tensor,
               window_size: int = 11) -> torch.Tensor:
    """1 − mean SSIM. Invariant gegen lokale Helligkeits-/Kontrastverschiebungen."""
    if pred.dim() == 3:
        pred = pred.unsqueeze(1)
        target = target.unsqueeze(1)
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    pad = window_size // 2
    kernel = torch.ones(1, 1, window_size, window_size,
                        device=pred.device, dtype=pred.dtype) / (window_size ** 2)

    mu1 = F.conv2d(pred, kernel, padding=pad)
    mu2 = F.conv2d(target, kernel, padding=pad)
    mu1_sq, mu2_sq, mu12 = mu1 ** 2, mu2 ** 2, mu1 * mu2

    s1 = F.conv2d(pred ** 2, kernel, padding=pad) - mu1_sq
    s2 = F.conv2d(target ** 2, kernel, padding=pad) - mu2_sq
    s12 = F.conv2d(pred * target, kernel, padding=pad) - mu12

    ssim_map = ((2 * mu12 + C1) * (2 * s12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (s1 + s2 + C2))
    return 1 - ssim_map.mean()


def _blur_robust_l1(pred: torch.Tensor, target: torch.Tensor,
                    sigma: float = 3.0,
                    cert: torch.Tensor | None = None,
                    warp_mode: str = "bilinear") -> torch.Tensor:
    """Pixel-L1 nach Gaussian-Blur auf gemeinsame Frequenzbandbreite.
    Reduziert die Strafe für Motion-Blur-Unterschiede zwischen Kanälen."""
    k = int(2 * 3 * sigma + 1) | 1

    def gauss_blur(x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        coords = torch.arange(k, dtype=x.dtype, device=x.device) - k // 2
        g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
        g = g / g.sum()
        x = F.conv2d(x, g.view(1, 1, 1, k), padding=(0, k // 2))
        x = F.conv2d(x, g.view(1, 1, k, 1), padding=(k // 2, 0))
        return x.squeeze(1)

    diff = (gauss_blur(pred) - gauss_blur(target)).abs()
    if cert is not None:
        if cert.dim() == 3:
            cert = cert.unsqueeze(1)
        if cert.shape[-2:] != diff.shape[-2:]:
            cert = F.interpolate(cert, size=diff.shape[-2:],
                                 mode=warp_mode, align_corners=False)
        return (cert * diff).sum() / (cert.sum() + 1e-6)
    return diff.mean()


def _pixel_l2(pred: torch.Tensor, target: torch.Tensor,
              cert: torch.Tensor | None = None,
              warp_mode: str = "bilinear") -> torch.Tensor:
    """Gewichtetes MSE (Original-Verhalten). warp_mode für Konsistenz im Interface."""
    if cert is not None and cert.dim() == 3:
        cert = cert.unsqueeze(1)
    err = (pred - target) ** 2
    if cert is not None:
        return (cert * err).mean()
    return err.mean()


def _to_gray(x: torch.Tensor) -> torch.Tensor:
    """(B,3,H,W) -> (B,1,H,W). Kanäle sind Kopien des Grauwerts, also Mittel=Kanal0."""
    if x.dim() == 3:
        x = x[None]
    if x.shape[1] > 1:
        x = x.mean(dim=1, keepdim=True)
    return x


def _to_orig(x: torch.Tensor) -> torch.Tensor:
    """(B,C,H,W) -> (B,1,H,W). Nur der ORIGINAL-Kanal (Kanal 0),
    keine aufaddierten/gelernten Zusatzkanäle."""
    if x.dim() == 3:
        x = x[None]
    return x[:, :1]


def _gen_consistency_loss(gen_A: torch.Tensor, gen_B: torch.Tensor,
                          grid_AB: torch.Tensor, grid_BA: torch.Tensor,
                          cert_AB: torch.Tensor, cert_BA: torch.Tensor,
                          warp_mode: str = "bilinear") -> torch.Tensor:
    """
    Anti-shortcut: generated channels must transform consistently under the
    estimated flow. Position/fingerprint channels fail this constraint.
    gen_A, gen_B: (B,2,H,W). grid_AB/grid_BA: (B,H,W,2) in [-1,1].
    """
    cert_AB_w = cert_AB.detach()
    cert_BA_w = cert_BA.detach()

    gen_A_to_B = F.grid_sample(gen_A, grid_BA, mode=warp_mode, align_corners=False)
    gen_B_to_A = F.grid_sample(gen_B, grid_AB, mode=warp_mode, align_corners=False)

    def w_l1(pred, target, cert):
        err = (pred - target).abs()
        # per-channel spatial normalize → removes magnitude loophole
        err = err / (err.mean(dim=(2, 3), keepdim=True) + 1e-6)
        return (cert * err).sum() / (cert.sum() * err.shape[1] + 1e-6)

    return 0.5 * (w_l1(gen_A_to_B, gen_B, cert_BA_w) +
                  w_l1(gen_B_to_A, gen_A, cert_AB_w))


def _gen_anticollapse_loss(gen_A: torch.Tensor, gen_B: torch.Tensor,
                           var_floor: float = 0.1) -> torch.Tensor:
    """
    Anti-collapse: per-channel spatial std floor + cross-channel decorrelation.
    Prevents the generator from drifting to a constant output.
    """
    std_A = gen_A.std(dim=(2, 3))  # (B,2)
    std_B = gen_B.std(dim=(2, 3))
    l_var = F.relu(var_floor - std_A).mean() + F.relu(var_floor - std_B).mean()

    a0 = gen_A[:, 0].flatten(1)
    a1 = gen_A[:, 1].flatten(1)
    corr = (a0 * a1).mean() / (a0.std() * a1.std() + 1e-6)
    l_decorr = corr ** 2

    return l_var + 0.5 * l_decorr


# ─────────────────────────────────────────────────────────────────────────────
# Lightning-Modul
# ─────────────────────────────────────────────────────────────────────────────

class RoMaFinetuneModule(L.LightningModule):
    def __init__(
        self,
        # --- bestehende Parameter ---
        lr=3e-4,
        train_stage="1",
        cycle_weight=1.0,
        cert_floor=0.35,
        cert_reg_weight=1.0,
        clahe=False,
        symmetric=None,
        warp_mode="bilinear",
        coarse_res=560,
        upsample_res=1024,
        amp_dtype="float32",
        use_lora=False,
        lora_cfg=None,
        train_params=None,
        on_matched=True,
        # --- NEU: Loss-Optionen ---
        loss_type: str = "gradient",
        norm_mode: str = "local",
        local_norm_window: int = 32,
        blur_sigma: float = 3.0,
        gradient_kernel: int = 3,
        ssim_window: int = 11,
        # --- NEU: Komponenten-Gewichte (loss_type="mixed") ---
        w_pixel: float = 0.0,
        w_gradient: float = 1.0,
        w_ssim: float = 0.3,
        w_blur: float = 0.0,
        # --- NEU: Certainty-Supervision ---
        cert_supervision: str = "cycle",
        # --- NEU: Multi-Scale ---
        multi_scale: bool = False,
        coarse_scale: int = 16,
        # --- Sonstiges ---
        channel_mode: str = "replicate",  # NEW: "replicate" | "learned"
        channel_gen_loss: bool = False,
        gen_base_ch: int = 32,
        gen_depth: int = 4,
        w_gen_cons: float = 0.0,
        w_gen_var: float = 0.0,
        gen_residual_scale=1,
        gen_target_only=False,
        loss_bidirectional=True,
        blur_head=False, 
        blur_head_depth=3, 
        blur_head_hidden=64,
        blur_head_sigma=100,
        max_blur=10,
        max_omega=0.3,
        w_blur_reg=0.01,
        w_blur_sm_reg=0,
        freeze_roma=False,
        **kwargs,
        ):

        super().__init__()
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.roma = roma_outdoor(
            device=self.device_,
            coarse_res=coarse_res,
            upsample_res=upsample_res,
            amp_dtype=getattr(torch, amp_dtype),
        )
        if symmetric is None:
            symmetric = bool(self.roma.symmetric)

        self.channel_mode = channel_mode
        self.channel_gen_loss = channel_gen_loss
        self.gen_residual_scale = gen_residual_scale
        self.gen_target_only = gen_target_only
        self.freeze_roma = freeze_roma

        if channel_mode in ("learned", "additive"):
            self.channel_gen = ChannelGenerator(base_ch=gen_base_ch, depth=gen_depth, out_ch=2)
        else:
            self.channel_gen = None  # "replicate": kein Generator

        self.blur_head = BlurHead(in_ch=4, max_len=max_blur, depth=blur_head_depth, hidden=blur_head_hidden, 
                                  smooth_sigma=blur_head_sigma) if blur_head else None

        self.save_hyperparameters()
        self._set_freeze(train_stage, use_lora=use_lora, lora_cfg=lora_cfg, train_params=train_params)
        self.warp_mode = warp_mode

    # ── Freeze-Logik ──────────────────────────────────────────────────────

    def _set_freeze(self, train_stage, use_lora=False, lora_cfg=None, 
                    train_params=None):
        if train_params is None:
            train_params = []

        for p in self.roma.parameters():
            p.requires_grad = False

        if use_lora:
            from peft import inject_adapter_in_model, LoraConfig
            cfg = LoraConfig(
                r=lora_cfg.get("r", 8),
                lora_alpha=lora_cfg.get("alpha", 16),
                lora_dropout=lora_cfg.get("dropout", 0.05),
                target_modules=lora_cfg["target_modules"],
            )
            self.roma = inject_adapter_in_model(cfg, self.roma)
            return

        stages = [train_stage] if isinstance(train_stage, str) else list(train_stage)
        for stage in stages:
            for p in self.roma.decoder.conv_refiner[stage].parameters():
                p.requires_grad = True

        for p in train_params:
            getattr(self.roma, p, None).requires_grad = True

        if self.freeze_roma:
            for p in self.roma.parameters():
                p.requires_grad = False

    # ── Lightning-Hooks ───────────────────────────────────────────────────

    def on_train_epoch_start(self):
        freeze_bn(self.roma.decoder.conv_refiner)

    def on_train_batch_start(self, batch, batch_idx):
        freeze_bn(self.roma.decoder.conv_refiner)

    # ── Forward ───────────────────────────────────────────────────────────

    def forward(self, im_A, im_B, im_A_up=None, im_B_up=None,
            symmetric=None, return_gen=False, compute_blur=True):
        if symmetric is None:
            symmetric = self.hparams.symmetric

        gen_A = gen_B = gen_A_up = gen_B_up = None
        gen_on_A = not self.gen_target_only          # A nur wenn nicht target_only

        if self.channel_mode == "learned":
            im_A = im_A[:, :1].repeat(1, 3, 1, 1)    # Default: A = replicate
            if gen_on_A:
                gen_A = self.channel_gen(im_A[:, :1])
                im_A = torch.cat([im_A[:, :1], gen_A], dim=1)
            gen_B = self.channel_gen(im_B[:, :1])
            im_B = torch.cat([im_B[:, :1], gen_B], dim=1)

            if im_A_up is not None:
                if gen_on_A:
                    im_A_up = make_rgb(im_A_up[:, :1], self.channel_gen)
                    gen_A_up = im_A_up[:, 1:]
                else:
                    im_A_up = im_A_up[:, :1].repeat(1, 3, 1, 1)
                im_B_up = make_rgb(im_B_up[:, :1], self.channel_gen)
                gen_B_up = im_B_up[:, 1:]

        elif self.channel_mode == "additive":
            s = self.gen_residual_scale
            im_A = im_A[:, :1].repeat(1, 3, 1, 1)    # Default: A = replicate
            if gen_on_A:
                gen_A = self.channel_gen(im_A[:, :1])
                im_A = im_A + s * F.pad(gen_A, (0, 0, 0, 0, 1, 0))
            gen_B = self.channel_gen(im_B[:, :1])
            im_B = im_B[:, :1].repeat(1, 3, 1, 1) + s * F.pad(gen_B, (0, 0, 0, 0, 1, 0))

            if im_A_up is not None:
                if gen_on_A:
                    im_A_up = make_rgb_residual(im_A_up[:, :1], self.channel_gen, scale=s)
                    gen_A_up = im_A_up[:, 1:]
                else:
                    im_A_up = im_A_up[:, :1].repeat(1, 3, 1, 1)
                im_B_up = make_rgb_residual(im_B_up[:, :1], self.channel_gen, scale=s)
                gen_B_up = im_B_up[:, 1:]

        # ── 1. Match OHNE Blur ──
        warp, cert = match_with_grad(self.roma, im_A, im_B, self.device_,
                                     symmetric=symmetric,
                                     im_A_up=im_A_up, im_B_up=im_B_up,
                                     warp_mode=self.warp_mode)

        # ── Grid + Certainty extrahieren ──
        grid_AB, cert_c = self._extract_grid_cert(warp, cert, symmetric)

        # ── Normalisierung (Original-Kanal) ──
        im_A_n, im_B_n, gen_A_n, gen_B_n = self._normalize_pair(
            im_A, im_B, gen_A, gen_B, im_A_up, im_B_up, gen_A_up, gen_B_up)

        # ── 2. B in A's Frame ──
        B_prime = F.grid_sample(im_B_n, grid_AB, mode=self.warp_mode,
                                align_corners=False)

        # ── 3. Blur-Head auf (A, B_prime, flow) ──
        A_blur = blur_len = blur_ang = None
        if compute_blur and self.blur_head is not None:
            flow = grid_AB.permute(0, 3, 1, 2)
            if flow.shape[-2:] != im_A_n.shape[-2:]:
                flow = F.interpolate(flow, size=im_A_n.shape[-2:],
                                     mode="bilinear", align_corners=False)
            head_in = torch.cat([im_A_n, B_prime, flow], dim=1)   # (B,4,H,W)
            Hh, Ww = im_A_n.shape[-2:]
            blur_len, blur_ang = self.blur_head(head_in, Hh, Ww)
            mb = extract_blur_map(blur_len, blur_ang, im_A_n,
                                       warp_mode=self.warp_mode)   # (2, H, W): length px, angle deg
            A_blur = apply_motion_kernel(
                im_A_n, mb[0], mb[1],
                block_step=16,
                max_len=self.blur_head.max_len,
                device=self.device)

        if return_gen:
            return dict(warp=warp, cert=cert,
                        grid_AB=grid_AB, cert_c=cert_c,
                        im_A_n=im_A_n, im_B_n=im_B_n,
                        B_prime=B_prime,
                        A_blur=A_blur, blur_len=blur_len, blur_ang=blur_ang,
                        gen_A=gen_A, gen_B=gen_B,
                        gen_A_up=gen_A_up, gen_B_up=gen_B_up, 
                        gen_A_n=gen_A_n, gen_B_n=gen_B_n)

        return warp, cert 

    # ── Normalisierung ────────────────────────────────────────────────────

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        mode = self.hparams.norm_mode

        if mode == "local":
            return _local_norm(x, window=self.hparams.local_norm_window)
        elif mode == "global":
            return _global_norm(x)
        elif mode == 'old':
            return _old_norm(x) 
        elif mode == 'old2':
            return _old2_norm(x) 

        return x

    # ── Loss-Dispatch ─────────────────────────────────────────────────────

    def _compute_pair_loss(self, pred: torch.Tensor, target: torch.Tensor,
                           cert: torch.Tensor | None) -> torch.Tensor:
        """Wählt den konfigurierten Loss-Typ aus."""
        lt = self.hparams.loss_type
        wm = self.warp_mode

        if lt == "pixel":
            return _pixel_l2(pred, target, cert, warp_mode=wm)

        if lt == "gradient":
            return _gradient_l1(pred, target, cert,
                                kernel_size=self.hparams.gradient_kernel,
                                warp_mode=self.warp_mode)

        if lt == "blur_robust":
            return _blur_robust_l1(pred, target,
                                   sigma=self.hparams.blur_sigma, cert=cert, warp_mode=wm)

        if lt == "ssim":
            return _ssim_loss(pred, target,
                              window_size=self.hparams.ssim_window)

        if lt == "mixed":
            total = torch.tensor(0.0, device=pred.device)
            if self.hparams.w_pixel > 0:
                total = total + self.hparams.w_pixel * _pixel_l2(
                    pred, target, cert, warp_mode=wm)
            if self.hparams.w_gradient > 0:
                total = total + self.hparams.w_gradient * _gradient_l1(
                    pred, target, cert,
                    kernel_size=self.hparams.gradient_kernel,
                    warp_mode=self.warp_mode)
            if self.hparams.w_ssim > 0:
                total = total + self.hparams.w_ssim * _ssim_loss(
                    pred, target, window_size=self.hparams.ssim_window)
            if self.hparams.w_blur > 0:
                total = total + self.hparams.w_blur * _blur_robust_l1(
                    pred, target, sigma=self.hparams.blur_sigma, cert=cert, warp_mode=wm)
            return total

        raise ValueError(f"Unbekannter loss_type: {lt}")

    # ── Helper: Grid + Certainty aus Warp extrahieren ──
    @staticmethod
    def _extract_grid_cert(warp, cert, sym):
        """(warp, cert) → (grid (B,H,W,2), cert (B,1,H,W))."""
        if sym:
            Wm = warp.shape[2] // 2
            grid = warp[:, :, :Wm, 2:]
            Wc = cert.shape[-1] // 2
            cert = cert[..., :Wc].unsqueeze(1)
        else:
            grid = warp[:, :, :, 2:]
            cert = cert.unsqueeze(1)
        return grid, cert

    def _normalize_pair(self, im_A, im_B, gen_A, gen_B, im_A_up, im_B_up,
                        gen_A_up, gen_B_up):
        if im_A_up is not None:
            im_A_n = self._normalize(_to_orig(im_A_up))   # ← nur Kanal 0
            im_B_n = self._normalize(_to_orig(im_B_up))   # ← nur Kanal 0
            gen_A_n = None if gen_A_up is None else self._normalize(gen_A_up)
            gen_B_n = None if gen_B_up is None else self._normalize(gen_B_up)
        else:
            im_A_n = self._normalize(_to_orig(im_A))      # ← nur Kanal 0
            im_B_n = self._normalize(_to_orig(im_B))      # ← nur Kanal 0
            gen_A_n = None if gen_A is None else self._normalize(gen_A)
            gen_B_n = None if gen_B is None else self._normalize(gen_B)
        return im_A_n, im_B_n, gen_A_n, gen_B_n

    def _certainty_supervision(self, cert_AB, cert_BA, B2, im_B_n, bidi):
        cert_sup = torch.tensor(0.0, device=self.device_)
        cmode = self.hparams.cert_supervision
        floor = self.hparams.cert_floor

        if cmode in ("floor", "both"):
            # cert_AB existiert IMMER (unidirektional = A→B)
            cert_sup = cert_sup + self.hparams.cert_reg_weight * (
                F.relu(floor - cert_AB.mean()) ** 2)
            if bidi:
                cert_sup = cert_sup + self.hparams.cert_reg_weight * (
                    F.relu(floor - cert_BA.mean()) ** 2)

        if cmode in ("cycle", "both") and bidi:
            cycle_err = (B2 - im_B_n).abs().detach()
            cycle_err_norm = cycle_err / (cycle_err.mean() + 1e-6)
            cert_sup = cert_sup + 0.5 * (
                (cycle_err_norm * (1.0 - cert_BA)).mean() +
                (cycle_err_norm * (1.0 - cert_AB)).mean())

        return cert_sup

    # ── Helper: Multi-Scale Coarse Loss (nur bidirektional) ──
    def _multi_scale_loss(self, im_A_n, im_B_n, grid_AB, grid_BA,
                          cert_AB, cert_BA, wm):
        scale = self.hparams.coarse_scale
        H_fine, W_fine = im_A_n.shape[-2:]
        H_c, W_c = max(1, H_fine // scale), max(1, W_fine // scale)

        im_A_c = F.interpolate(im_A_n, size=(H_c, W_c), mode=wm, align_corners=False)
        im_B_c = F.interpolate(im_B_n, size=(H_c, W_c), mode=wm, align_corners=False)
        grid_AB_c = F.interpolate(
            grid_AB.permute(0, 3, 1, 2), size=(H_c, W_c),
            mode=wm, align_corners=False).permute(0, 2, 3, 1)
        grid_BA_c = F.interpolate(
            grid_BA.permute(0, 3, 1, 2), size=(H_c, W_c),
            mode=wm, align_corners=False).permute(0, 2, 3, 1)
        cert_AB_c = F.interpolate(cert_AB, size=(H_c, W_c), mode=wm, align_corners=False)
        cert_BA_c = F.interpolate(cert_BA, size=(H_c, W_c), mode=wm, align_corners=False)

        A_c = F.grid_sample(im_A_c, grid_BA_c, mode=wm, align_corners=False)
        B_c = F.grid_sample(im_B_c, grid_AB_c, mode=wm, align_corners=False)

        return (
            _pixel_l2(A_c, im_B_c, cert_BA_c.detach(), warp_mode=wm) +
            _pixel_l2(B_c, im_A_c, cert_AB_c.detach(), warp_mode=wm)
        )

    # ── Helper: Blur-Feld Regularisierung ──
    def _blur_regularization(self, blur_len, blur_ang):
        #sm = (blur_len[:, :, 1:, :] - blur_len[:, :, :-1, :]).abs().mean() + \
        #     (blur_len[:, :, :, 1:] - blur_len[:, :, :, :-1]).abs().mean()
        #sm += (blur_ang[:, :, 1:, :] - blur_ang[:, :, :-1, :]).abs().mean()
        sm = blur_len.abs().mean()
        return sm

    def _blur_smoothness_regularization(self, blur_len, blur_ang):
        sm = (blur_len[:, :, 1:, :] - blur_len[:, :, :-1, :]).abs().mean() + \
             (blur_len[:, :, :, 1:] - blur_len[:, :, :, :-1]).abs().mean()
        sm += (blur_ang[:, :, 1:, :] - blur_ang[:, :, :-1, :]).abs().mean()
        return sm

    # ── Symmetrischer Transfer-Loss ───────────────────────────────────────
    def _symmetric_transfer_loss(self, batch):
        im_A = batch["im_A"].to(self.device_)
        im_B = batch["im_B"].to(self.device_)
        im_A_up = batch.get("im_A_up")
        im_B_up = batch.get("im_B_up")
        if im_A_up is not None:
            im_A_up, im_B_up = im_A_up.to(self.device_), im_B_up.to(self.device_)

        sym = self.hparams.symmetric
        wm = self.warp_mode
        bidi = self.hparams.loss_bidirectional

        # ── 1. Primärer Pass A→B (inkl. Blur) ──
        o = self.forward(im_A, im_B, im_A_up=im_A_up, im_B_up=im_B_up,
                         symmetric=sym, return_gen=True, compute_blur=True)
        grid_AB = o["grid_AB"]
        cert_AB = o["cert_c"]
        cert_AB_w = cert_AB.detach()
        im_A_n, im_B_n = o["im_A_n"], o["im_B_n"]
        gen_A_n, gen_B_n = o["gen_A_n"], o["gen_B_n"]
        B_prime = o["B_prime"]

        # ── Blur-field regularization (NEW) ──
        if self.blur_head is not None and self.hparams.w_blur_reg > 0:
            blur_len, blur_ang = o["blur_len"], o["blur_ang"]
            if blur_len is not None and blur_ang is not None:
                blur_reg = self._blur_regularization(blur_len, blur_ang)
                blur_reg_sm = self._blur_smoothness_regularization(blur_len, blur_ang)
            else:
                blur_reg = torch.tensor(0.0, device=self.device_)
                blur_reg_sm = torch.tensor(0.0, device=self.device_)
        else:
            blur_reg = torch.tensor(0.0, device=self.device_)
            blur_reg_sm = torch.tensor(0.0, device=self.device_)

        # Primärer Alignment-Loss: B auf A (A bleibt liegen)
        if o["A_blur"] is not None:
            loss_B = self._compute_pair_loss(o["A_blur"], B_prime, cert_AB_w)
        else:
            loss_B = self._compute_pair_loss(im_A_n, B_prime, cert_AB_w)

        loss_A = torch.tensor(0.0, device=self.device_)
        loss_cycle = torch.tensor(0.0, device=self.device_)
        B2 = None
        grid_BA = None
        cert_BA = cert_AB   # Fallback, damit Return bei bidi=False sicher ist

        if bidi:
            warp_BA, cert_BA_raw = self.forward(
                im_B, im_A, im_A_up=im_B_up, im_B_up=im_A_up,
                symmetric=sym, return_gen=False, compute_blur=False)
            grid_BA, cert_BA = self._extract_grid_cert(warp_BA, cert_BA_raw, sym)
            cert_BA_w = cert_BA.detach()

            A_prime = F.grid_sample(im_A_n, grid_BA, mode=wm, align_corners=False)
            loss_A = self._compute_pair_loss(A_prime, im_B_n, cert_BA_w)

            B2 = F.grid_sample(B_prime, grid_AB, mode=wm, align_corners=False)
            loss_cycle = self._compute_pair_loss(B2, im_B_n, cert_AB_w)

        # ── Generator-Loss ──
        gen_active = (self.channel_mode in ("learned", "additive")
                      and (self.channel_gen_loss or self.channel_mode == "learned"))
        if gen_active and bidi and not self.gen_target_only:
            loss_gen_cons = _gen_consistency_loss(
                gen_A_n, gen_B_n, grid_AB, grid_BA, cert_AB, cert_BA, warp_mode=wm)
        else:
            loss_gen_cons = torch.tensor(0.0, device=self.device_)

        if gen_active and gen_B_n is not None:
            loss_gen_var = _gen_anticollapse_loss(gen_B_n)
        else:
            loss_gen_var = torch.tensor(0.0, device=self.device_)

        # ── Multi-Scale (nur bidirektional) ──
        if self.hparams.multi_scale and bidi:
            loss_coarse = self._multi_scale_loss(
                im_A_n, im_B_n, grid_AB, grid_BA, cert_AB, cert_BA, wm)
        else:
            loss_coarse = torch.tensor(0.0, device=self.device_)

        # ── Certainty-Supervision ──
        cert_sup = self._certainty_supervision(cert_AB, cert_BA, B2, im_B_n, bidi)

        # ── Gesamt ──
        total = (loss_A + loss_B +
                 self.hparams.cycle_weight * loss_cycle +
                 loss_coarse + cert_sup +
                 self.hparams.w_blur_reg * blur_reg +
                 self.hparams.w_blur_sm_reg * blur_reg_sm +
                 self.hparams.w_gen_cons * loss_gen_cons +
                 self.hparams.w_gen_var * loss_gen_var)

        cert_BA_mean = cert_BA.mean()
        return (total,
                cert_AB.mean(), cert_BA_mean,
                loss_A.detach(), loss_B.detach(),
                loss_cycle.detach(), cert_sup.detach(),
                loss_coarse.detach(), o)

    # ── Training / Validation Steps ───────────────────────────────────────

    def training_step(self, batch, batch_idx):
        loss, cAB, cBA, lA, lB, lc, cr, lcoarse, o = self._symmetric_transfer_loss(batch)
        self.log("train/loss_A", lA, batch_size=1)
        self.log("train/loss_B", lB, batch_size=1)
        self.log("train/loss_cycle", lc, batch_size=1)
        self.log("train/loss_coarse", lcoarse, batch_size=1)
        self.log("train/cert_AB", cAB, batch_size=1)
        self.log("train/cert_BA", cBA, batch_size=1)
        self.log("train/cert_sup", cr, batch_size=1)

        if self.blur_head is not None:
            self.log("train/blur/len_mean", o["blur_len"].mean())
            self.log("train/blur/len_std",  o["blur_len"].std())
            self.log("train/blur/ang_std",  o["blur_ang"].std())

        return loss

    def validation_step(self, batch, batch_idx):
        loss, cAB, cBA, lA, lB, lc, cr, lcoarse, o = self._symmetric_transfer_loss(batch)
        self.log("val/loss_A", lA, batch_size=1)
        self.log("val/loss_B", lB, batch_size=1)
        self.log("val/loss_cycle", lc, batch_size=1)
        self.log("val/loss_coarse", lcoarse, batch_size=1)
        self.log("val/cert_AB", cAB, batch_size=1)
        self.log("val/cert_BA", cBA, batch_size=1)
        self.log("val/cert_sup", cr, batch_size=1)
        self.log("val/loss", loss, batch_size=1)
        
        if self.blur_head is not None:
            self.log("val/blur/len_mean", o["blur_len"].mean())
            self.log("val/blur/len_std",  o["blur_len"].std())
            self.log("val/blur/ang_std",  o["blur_ang"].std())

        return loss

    # ── Optimizer ─────────────────────────────────────────────────────────

    def configure_optimizers(self):
        trainable = [p for p in self.roma.parameters() if p.requires_grad]
        if self.channel_gen is not None:
            trainable += list(self.channel_gen.parameters())
        if self.blur_head is not None:
            trainable += list(self.blur_head.parameters())
        return torch.optim.AdamW(trainable, lr=self.hparams.lr, weight_decay=1e-4)

# ─────────────────────────────────────────────────────────────────────────────
# Inferenz-Wrapper
# ─────────────────────────────────────────────────────────────────────────────

class RomaMatcher:
    """
    Bekommt IMMER ein RoMaFinetuneModule (Vanilla oder trainiert).
    Der Forward läuft über module.forward → identisch zum Trainingspfad.
    """

    def __init__(self, module, device=None, symmetric=None,
                 warp_mode=None, clahe=None, on_matched=None, **kwargs):
        self.module = module
        self.module.eval()
        self.device = device or self.module.device_
        self.symmetric = (module.hparams.get("symmetric", False)
                          if symmetric is None else symmetric)
        self.warp_mode = (module.hparams.get("warp_mode", "bilinear")
                          if warp_mode is None else warp_mode)
        self.clahe = (module.hparams.get("clahe", False)
                      if clahe is None else clahe)
        self.on_matched = (module.hparams.get("on_matched", False)
                           if on_matched is None else on_matched)

    @classmethod
    def from_checkpoint(cls, ckpt_path, strict=False, **kwargs):
        print(f"Loading finetuned RoMa from {ckpt_path} (strict={strict})")

        # 1. Modul-Struktur aus den Hyperparametern bauen (mit blur_head)
        module = RoMaFinetuneModule(**kwargs)

        # 2. Checkpoint laden und Gewichte anwenden
        ckpt = torch.load(ckpt_path, map_location=kwargs.get("device"), weights_only=False)
        state = ckpt.get("state_dict", ckpt)

        missing, unexpected = module.load_state_dict(state, strict=strict)

        # Report: missing = keys im Modell, aber nicht im Checkpoint (z. B. blur_head.*)
        #         unexpected = keys im Checkpoint, aber nicht im Modell
        if missing:
            print(f"[load] {len(missing)} missing keys (kept at init):")
            for k in missing:
                print("   missing:", k)
        if unexpected:
            print(f"[load] {len(unexpected)} unexpected keys (ignored):")
            for k in unexpected:
                print("   unexpected:", k)

        return cls(module, **kwargs)

    @classmethod
    def vanilla(cls, **kwargs):
        module = RoMaFinetuneModule(**kwargs)
        return cls(module, **kwargs)

    # ── helpers (symmetry-aware extraction) ──────────────────────────────────────
    def _extract_flow_sym(self, warp, symmetric):
        """Absolute target grid in [-1,1] (B,H,W,2) — for grid_sample / _warp."""
        if symmetric and warp.shape[2] % 2 == 0:
            warp = warp[:, :, :warp.shape[2] // 2, :]
        return warp[:, :, :, 2:]

    def _extract_disp_sym(self, warp, symmetric):
        """Displacement (tgt - src) in [-1,1] (B,H,W,2) — for depth triangulation.
        Must be computed from the FULL warp (src half is discarded by sym-slicing)."""
        disp = warp[..., 2:] - warp[..., :2]  # to_displacement
        if symmetric and warp.shape[2] % 2 == 0:
            disp = disp[:, :, :disp.shape[2] // 2, :]
        return disp

    # ─────────────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def match_batch(self, batch, master_band, symmetric=None):
        sym = self.symmetric if symmetric is None else symmetric
        results = {}

        for item in batch:
            ref_orig, tgt_orig = item["orig_A"], item["orig_B"]
            ref_mask, tgt_mask = item["mask_A"], item["mask_B"]

            fwd_kwargs = {}
            if "im_A_up" in item:
                fwd_kwargs = {"im_A_up": item["im_A_up"][None],
                              "im_B_up": item["im_B_up"][None]}

            out = self.module.forward(
                item["im_A"][None], item["im_B"][None],
                symmetric=sym, return_gen=True, compute_blur=True, **fwd_kwargs)

            warp = out["warp"] if isinstance(out, dict) else out[0]

            # absolute grid → warping; displacement → depth
            flow_AB = self._extract_flow_sym(warp, sym)  # (B,H,W,2) grid
            disp_AB = self._extract_disp_sym(warp, sym)  # (B,H,W,2) displacement

            # resample displacement to ref_orig resolution (same grid _warp uses)
            H0, W0 = ref_orig.shape[:2]
            disp_tile = F.interpolate(
                disp_AB.permute(0, 3, 1, 2), size=(H0, W0),
                mode=self.warp_mode, align_corners=False).permute(0, 2, 3, 1)
            disp_tile = disp_tile[0].cpu().numpy()  # (H0,W0,2)

            if self.module.blur_head is None:
                ref = ref_orig
            else:
                blur_len = out['blur_len']
                blur_ang = out['blur_ang']
                mb = extract_blur_map(blur_len, blur_ang, ref_orig,
                                      warp_mode=self.warp_mode)  # (2, H, W)
                arr = torch.from_numpy(ref_orig)[None, None].float()
                ref = apply_motion_kernel(arr, mb[0], mb[1],
                                          block_step=16,
                                          max_len=self.module.blur_head.max_len,
                                          device=self.device)[0, 0].cpu().numpy().astype(np.float32)

            # Radiance UND Maske mit demselben (absoluten) Flow warpen
            tgt_warped = self._warp(ref_orig, tgt_orig, flow_AB)
            tgt_mask_warped = self._warp(
                ref_mask.astype(np.float32),
                tgt_mask.astype(np.float32),
                flow_AB) > 0.5
            ref_mask_out = ref_mask

            results.setdefault(item["pair_idx"], {})[item["tile_idx"]] = (
                ref, tgt_warped, ref_mask_out, tgt_mask_warped,
                item["full_size"], item["tiles_per_side"],
                {"blur_len": out.get("blur_len"), "blur_ang": out.get("blur_ang")},
                disp_tile,  # displacement for depth
            )

        out = []
        for pi, tiles in results.items():
            tiles = [tiles[k] for k in sorted(tiles)]  # row-major by tile_idx
            tps = tiles[0][5]
            full = tiles[0][4]
            if tps == 1:
                ref, tgtw, rm, tm, _, _, blur_raw, disp = tiles[0]
            else:
                ts = tiles[0][0].shape[0]
                ref = merge_tiles_to_image([t[0] for t in tiles], tps, ts, full)
                tgtw = merge_tiles_to_image([t[1] for t in tiles], tps, ts, full)
                rm = merge_tiles_to_image([t[2].astype(np.float32) for t in tiles], tps, ts, full) > 0.5
                tm = merge_tiles_to_image([t[3].astype(np.float32) for t in tiles], tps, ts, full) > 0.5
                blur_raw = merge_blur_tiles([t[6] for t in tiles], tps, ts, full)
                disp = merge_flow_tiles([t[7] for t in tiles], tps, ts, full)

            out.append({
                "idx": pi, "ref": ref, "tgt_warped": tgtw,
                "ref_mask": rm, "tgt_mask": tm,
                "blur": blur_raw,
                "flow": disp,  # ← displacement, consumed by depth
                "is_757_master": (master_band == "Rad757"),
                "status": 0,
            })
        return out

    def _warp(self, ref_orig, tgt_orig, flow_AB):
        """Warpt tgt_orig mit flow_AB. warp_mode wird hier durchgereicht."""
        H, W = ref_orig.shape[:2]
        grid = F.interpolate(flow_AB.permute(0, 3, 1, 2),
                             size=(H, W), mode=self.warp_mode, align_corners=False)
        grid = grid.permute(0, 2, 3, 1)
        tgt = np.stack([tgt_orig] * 3, axis=-1).astype(np.float32)
        tgt = torch.from_numpy(np.ascontiguousarray(tgt)).permute(
            2, 0, 1).unsqueeze(0).to(self.device)
        warped = F.grid_sample(tgt, grid, mode=self.warp_mode, align_corners=False)
        return warped[0, 0].cpu().numpy()

