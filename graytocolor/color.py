"""Differentiable full-range BT.601 luma/chroma and exact CIELAB / CIEDE2000.

Y is in [0, 1]; Cb and Cr are centered at zero in display sRGB space.
CIELAB and CIEDE2000 follow IEC 61966-2-1 (sRGB D65) and Sharma et al. (2005).
"""
import math
import torch


def rgb_to_ycbcr(rgb):
    r, g, b = rgb.split(1, dim=1)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return torch.cat((y, (b - y) / 1.772, (r - y) / 1.402), dim=1)


def ycbcr_to_rgb(y, chroma, gamut_map=True, return_scale=False):
    cb, cr = chroma.split(1, dim=1)
    offsets = torch.cat((1.402 * cr,
                         -(0.114 * 1.772 * cb + 0.299 * 1.402 * cr) / 0.587,
                         1.772 * cb), dim=1)
    scale = torch.ones_like(y)
    if gamut_map:
        # Contract chroma uniformly until RGB fits [0, 1] while preserving Y.
        bounds = torch.where(offsets >= 0, (1 - y) / offsets.abs().clamp_min(1e-6),
                             y / offsets.abs().clamp_min(1e-6))
        scale = bounds.amin(dim=1, keepdim=True).clamp(0, 1)
        offsets = offsets * scale
    rgb = y + offsets
    if return_scale:
        return rgb, scale
    return rgb


def srgb_to_lab(rgb):
    """Convert sRGB in [0, 1] (Bx3xHxW) to CIELAB (D65, 2-deg observer) in fp32."""
    with torch.autocast(device_type=rgb.device.type, enabled=False):
        x = rgb.float().clamp(0.0, 1.0)
        lin = torch.where(
            x <= 0.04045,
            x / 12.92,
            ((x + 0.055) / 1.055).clamp_min(1e-7).pow(2.4),
        )
        r, g, b = lin.split(1, dim=1)
        # IEC 61966-2-1 sRGB -> XYZ (D65)
        X = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
        Y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
        Z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

        delta = 6.0 / 29.0
        delta3 = delta ** 3
        factor = 1.0 / (3.0 * delta * delta)
        offset = 4.0 / 29.0

        def f(t):
            return torch.where(t > delta3, t.clamp_min(1e-12).pow(1.0 / 3.0), factor * t + offset)

        fx, fy, fz = f(X), f(Y), f(Z)
        L = 116.0 * fy - 16.0
        a = 500.0 * (fx - fy)
        b_ch = 200.0 * (fy - fz)
        return torch.cat((L, a, b_ch), dim=1)


def ciede2000_from_lab(lab1, lab2, kL=1.0, kC=1.0, kH=1.0):
    """Exact Sharma et al. (2005) CIEDE2000 on Bx3xHxW CIELAB tensors.

    Returns per-pixel Delta E00 map of shape BxHxW in fp32.
    """
    with torch.autocast(device_type=lab1.device.type, enabled=False):
        L1, a1, b1 = lab1.float().unbind(dim=1)
        L2, a2, b2 = lab2.float().unbind(dim=1)

        C1 = torch.sqrt(a1 * a1 + b1 * b1 + 1e-12)
        C2 = torch.sqrt(a2 * a2 + b2 * b2 + 1e-12)
        C_bar = 0.5 * (C1 + C2)
        C_bar7 = C_bar.pow(7)
        G = 0.5 * (1.0 - torch.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))

        a1p = (1.0 + G) * a1
        a2p = (1.0 + G) * a2
        C1p = torch.sqrt(a1p * a1p + b1 * b1 + 1e-12)
        C2p = torch.sqrt(a2p * a2p + b2 * b2 + 1e-12)

        rad2deg = 180.0 / math.pi
        deg2rad = math.pi / 180.0

        def hue_deg(b, ap):
            h = torch.atan2(b, ap) * rad2deg
            h = torch.where(h < 0.0, h + 360.0, h)
            zero = (b.abs() < 1e-12) & (ap.abs() < 1e-12)
            return torch.where(zero, torch.zeros_like(h), h)

        h1p = hue_deg(b1, a1p)
        h2p = hue_deg(b2, a2p)

        dLp = L2 - L1
        dCp = C2p - C1p

        C_prod_zero = (C1p * C2p) < 1e-10
        dh = h2p - h1p
        dhp = torch.where(
            C_prod_zero,
            torch.zeros_like(dh),
            torch.where(
                dh.abs() <= 180.0,
                dh,
                torch.where(dh > 180.0, dh - 360.0, dh + 360.0),
            ),
        )
        dHp = 2.0 * torch.sqrt((C1p * C2p).clamp_min(0.0)) * torch.sin(0.5 * dhp * deg2rad)

        Lp_bar = 0.5 * (L1 + L2)
        Cp_bar = 0.5 * (C1p + C2p)

        h_sum = h1p + h2p
        h_diff_abs = (h1p - h2p).abs()
        hp_bar = torch.where(
            C_prod_zero,
            h_sum,
            torch.where(
                h_diff_abs <= 180.0,
                0.5 * h_sum,
                torch.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
            ),
        )

        T = (
            1.0
            - 0.17 * torch.cos((hp_bar - 30.0) * deg2rad)
            + 0.24 * torch.cos((2.0 * hp_bar) * deg2rad)
            + 0.32 * torch.cos((3.0 * hp_bar + 6.0) * deg2rad)
            - 0.20 * torch.cos((4.0 * hp_bar - 63.0) * deg2rad)
        )

        d_theta = 30.0 * torch.exp(-((hp_bar - 275.0) / 25.0).square())
        Cp_bar7 = Cp_bar.pow(7)
        RC = 2.0 * torch.sqrt(Cp_bar7 / (Cp_bar7 + 25.0 ** 7))

        Lp_minus_50_sq = (Lp_bar - 50.0).square()
        SL = 1.0 + (0.015 * Lp_minus_50_sq) / torch.sqrt(20.0 + Lp_minus_50_sq)
        SC = 1.0 + 0.045 * Cp_bar
        SH = 1.0 + 0.015 * Cp_bar * T
        RT = -torch.sin(2.0 * d_theta * deg2rad) * RC

        tL = dLp / (kL * SL)
        tC = dCp / (kC * SC)
        tH = dHp / (kH * SH)
        de_sq = (tL * tL + tC * tC + tH * tH + RT * tC * tH).clamp_min(0.0)
        return torch.sqrt(de_sq)


def ciede2000(pred_rgb, target_rgb):
    """Mean per-image CIEDE2000 between two sRGB [0, 1] Bx3xHxW tensors -> shape [B]."""
    de_map = ciede2000_from_lab(srgb_to_lab(pred_rgb), srgb_to_lab(target_rgb))
    return de_map.mean(dim=(1, 2))
