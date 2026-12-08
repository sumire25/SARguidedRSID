"""Modular building blocks for SAR-guided remote sensing dehazing.

Implements:
- Core blocks: ChannelNorm, GatedBlock, ChannelAttention, LaplacianHighPass
- QualityFusion: Convolutional HPDM/PFM analogue (baseline selective fusion)
- SIBFFusion: Channel-wise VIB + Local-Global Clear-Sky Gate + Dirac Skip Lock
  (adapted from IB-HFN, Guo et al., arXiv:2606.09347)
- MAFM: Multidimensional Attention-guided Fusion for luma/chroma alignment
  (adapted from ICLR, Xu et al., arXiv:2511.13607)
- SSCMChroma: SAR-indexed non-local clear-to-hazy chrominance cross-attention
  (adapted from PIU-CR, Fan et al., arXiv:2611.27093)
- CSAMBlock: Multi-scale RGB color calibration + QKV attention + DWConv3x3
  (adapted from MCAF-Net, Zhu et al., TGRS 2025 / arXiv:2503.17966)
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


class ChannelNorm(nn.Module):
    """Normalize channels at each pixel; no running or spatial statistics."""
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        mean = x.mean(1, keepdim=True)
        var = (x - mean).square().mean(1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + 1e-6) * self.weight + self.bias


class GatedBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = ChannelNorm(channels)
        self.expand = nn.Conv2d(channels, channels * 2, 1)
        self.spatial = nn.Conv2d(channels * 2, channels * 2, 3,
                                 padding=1, groups=channels * 2)
        self.project = nn.Conv2d(channels, channels, 1)
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x):
        a, b = self.spatial(self.expand(self.norm(x))).chunk(2, dim=1)
        return x + self.scale * self.project(F.gelu(a) * b)


class ChannelAttention(nn.Module):
    """Global context through transposed channel attention, O(C^2) memory."""
    def __init__(self, channels, heads=4):
        super().__init__()
        self.heads = math.gcd(channels, heads)
        self.norm = ChannelNorm(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.depthwise = nn.Conv2d(channels * 3, channels * 3, 3,
                                   padding=1, groups=channels * 3)
        self.out = nn.Conv2d(channels, channels, 1)
        self.temperature = nn.Parameter(torch.ones(self.heads, 1, 1))

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.depthwise(self.qkv(self.norm(x))).chunk(3, dim=1)
        q, k, v = [t.reshape(b, self.heads, c // self.heads, h * w)
                   for t in (q, k, v)]
        with torch.autocast(device_type=x.device.type, enabled=False):
            q = F.normalize(q.float(), dim=-1)
            k = F.normalize(k.float(), dim=-1)
            attention = ((q @ k.transpose(-2, -1)) * self.temperature.float()).softmax(-1)
            z = (attention @ v.float()).reshape(b, c, h, w).to(x.dtype)
        return x + self.out(z)


def blocks(channels, count):
    return nn.Sequential(*(GatedBlock(channels) for _ in range(count)))


class LaplacianHighPass(nn.Module):
    """Extract zero-mean high-frequency details from SAR via Gaussian subtraction."""
    def __init__(self, channels=1, kernel_size=5, sigma=1.5):
        super().__init__()
        k = torch.arange(kernel_size) - kernel_size // 2
        gauss_1d = torch.exp(-k.float() ** 2 / (2 * sigma ** 2))
        gauss_2d = gauss_1d[:, None] * gauss_1d[None, :]
        gauss_2d = (gauss_2d / gauss_2d.sum()).view(1, 1, kernel_size, kernel_size)
        self.register_buffer('kernel', gauss_2d.repeat(channels, 1, 1, 1))
        self.pad = kernel_size // 2

    def forward(self, x):
        low = F.conv2d(x, self.kernel.to(dtype=x.dtype, device=x.device),
                       padding=self.pad, groups=x.shape[1])
        return x - low


class QualityFusion(nn.Module):
    """Convolutional discrepancy + quality-weighted selective SAR-optical fusion.

    Baseline selective fusion inspired by DehazeMamba's HPDM/PFM principles.
    Returns (fused, haze_mask, kl_loss).
    """
    def __init__(self, channels):
        super().__init__()
        self.align = nn.Conv2d(channels, channels, 1)
        self.region = nn.Sequential(nn.Conv2d(channels * 3, channels, 1),
                                    nn.GELU(), nn.Conv2d(channels, 1, 3, padding=1))
        self.coarse = nn.Sequential(nn.Conv2d(channels * 2, channels, 1),
                                    GatedBlock(channels))
        self.quality = nn.Conv2d(channels, channels, 1)
        self.refine = nn.Sequential(nn.Conv2d(channels * 3, channels, 1),
                                    GatedBlock(channels))

    def forward(self, optical, sar):
        sar = self.align(sar)
        haze = self.region(torch.cat((optical, sar, (optical - sar).abs()), 1)).sigmoid()
        coarse = self.coarse(torch.cat(((1 - haze) * optical, haze * sar), 1))
        quality = self.quality(coarse).sigmoid()
        refined = self.refine(torch.cat((quality * optical, (1 - quality) * sar, coarse), 1))
        zero_kl = optical.new_zeros((), dtype=torch.float32)
        return optical + haze * refined, haze, zero_kl


class ChannelVIB(nn.Module):
    """Channel-wise Variational Information Bottleneck with negative prior anchor.

    Suppresses unstructured SAR speckle channels while preserving 2D spatial layout
    (Guo et al., IB-HFN, arXiv:2606.09347, Eqs. 1-3).
    """
    def __init__(self, channels, mu_prior=-2.0, tau=0.5):
        super().__init__()
        hidden = max(8, channels // 2)
        self.mu_prior = float(mu_prior)
        self.tau = float(tau)
        self.encoder = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, channels * 2, 1),
        )
        # Initialize mu near 0 so initial sigmoid gate is open (~0.5) before DWS ramps KL.
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            gap = F.adaptive_avg_pool2d(x.float(), 1)
            mu, logvar = self.encoder(gap).chunk(2, dim=1)
            logvar = logvar.clamp(-10.0, 2.0)
            std = (0.5 * logvar).exp()
            if self.training:
                z = mu + self.tau * std * torch.randn_like(std)
            else:
                z = mu
            gate = torch.sigmoid(z)
            kl = 0.5 * ((mu - self.mu_prior).square() + logvar.exp() - 1.0 - logvar).mean()
        return x * gate.to(x.dtype), kl


class LocalGlobalGate(nn.Module):
    """Clamped clear-sky spatial gate combining local depthwise and global context."""
    def __init__(self, channels, eps_min=0.05, eps_max=0.95):
        super().__init__()
        self.eps_min = float(eps_min)
        self.eps_max = float(eps_max)
        hidden = max(8, channels // 2)
        self.local_branch = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv2d(channels, 1, 1),
        )
        self.global_branch = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, 1, 1),
        )

    def forward(self, optical, sar):
        cat = torch.cat((optical, sar), dim=1)
        loc = self.local_branch(cat)
        glob = self.global_branch(F.adaptive_avg_pool2d(cat, 1))
        return (loc + glob).sigmoid().clamp(self.eps_min, self.eps_max)


class SIBFFusion(nn.Module):
    """Spatial Information Bottleneck Fusion with Dirac-initialized clear-sky lock.

    Combines Channel-VIB speckle compression on SAR/optical features, clamped
    clear-sky routing M_joint, and a Dirac-initialized 1x1 optical skip lock
    (Guo et al., IB-HFN, arXiv:2606.09347, Eqs. 1-6).
    Returns (fused, haze_mask, kl_loss).
    """
    def __init__(self, channels, mu_prior=-2.0, tau=0.5, eps_min=0.05, eps_max=0.95):
        super().__init__()
        self.align = nn.Conv2d(channels, channels, 1)
        self.vib_sar = ChannelVIB(channels, mu_prior=mu_prior, tau=tau)
        self.vib_opt = ChannelVIB(channels, mu_prior=0.0, tau=tau)
        self.gate = LocalGlobalGate(channels, eps_min=eps_min, eps_max=eps_max)
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            ChannelNorm(channels),
            nn.GELU(),
            GatedBlock(channels),
        )
        self.dirac_skip = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.dirac_(self.dirac_skip.weight)
        self.lambda_skip = nn.Parameter(torch.tensor(1.0))

    def forward(self, optical, sar):
        sar = self.align(sar)
        sar_pure, kl_sar = self.vib_sar(sar)
        opt_pure, kl_opt = self.vib_opt(optical)
        m_clear = self.gate(optical, sar_pure)
        haze = 1.0 - m_clear
        opt_safe = optical * m_clear + opt_pure * haze
        f_main = self.fuse(torch.cat((opt_safe, sar_pure * haze), dim=1))
        # Preserve residual optical path in hazy regions while locking clear-sky identity via Dirac skip.
        fused = haze * (opt_safe + f_main) + self.lambda_skip * (self.dirac_skip(optical) * m_clear)
        return fused, haze, kl_sar + kl_opt


class MAFM(nn.Module):
    """Multidimensional Attention-guided Fusion Module for luma/chroma alignment.

    Aligns distributional gap between luminance (f_luma) and chrominance (f_chroma)
    features via parallel channel+pixel and spatial+pixel dynamic gating
    (Xu et al., ICLR, arXiv:2511.13607, Eqs. 1-5).
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(4, channels // 4)
        self.ca = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )
        self.sa = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3),
            nn.Sigmoid(),
        )
        pa_hidden = max(8, channels // 2)
        self.pa_c = nn.Sequential(
            nn.Conv2d(channels * 2, pa_hidden, 1),
            nn.GELU(),
            nn.Conv2d(pa_hidden, channels, 1),
            nn.Sigmoid(),
        )
        self.pa_s = nn.Sequential(
            nn.Conv2d(channels * 2, pa_hidden, 1),
            nn.GELU(),
            nn.Conv2d(pa_hidden, channels, 1),
            nn.Sigmoid(),
        )
        self.mix_logits = nn.Parameter(torch.zeros(2))
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, f_chroma, f_luma):
        f_init = f_luma + f_chroma
        ca_feat = f_init * self.ca(F.adaptive_avg_pool2d(f_init, 1))
        sa_in = torch.cat((f_init.mean(1, keepdim=True), f_init.amax(1, keepdim=True)), dim=1)
        sa_feat = f_init * self.sa(sa_in)
        w_c = self.pa_c(torch.cat((ca_feat + f_init, f_init), dim=1))
        w_s = self.pa_s(torch.cat((sa_feat + f_init, f_init), dim=1))
        mix = F.softmax(self.mix_logits, dim=0)
        w = mix[0] * w_c + mix[1] * w_s
        return self.proj(f_init + w * f_luma + (1.0 - w) * f_chroma)


class SSCMChroma(nn.Module):
    """Structure-Guided Spectral Cross-Attention for dense-haze chroma recovery.

    Uses SAR structure features strictly as similarity queries/keys to transfer
    reliable clear-region optical chrominance features into hazy pixels
    (adapted from PIU-CR, Fan et al., arXiv:2611.27093, Eq. 17).
    Adaptively pools to <= pool_max x pool_max to keep O(N^2) attention bounded
    at arbitrary inference resolutions (e.g. 512x512, 1024x1024).
    """
    def __init__(self, channels, attn_dim=None, pool_max=32):
        super().__init__()
        self.attn_dim = attn_dim or max(16, channels // 2)
        self.pool_max = int(pool_max)
        self.sar_norm = ChannelNorm(channels)
        self.chroma_norm = ChannelNorm(channels)
        self.q_proj = nn.Conv2d(channels, self.attn_dim, 1)
        self.k_proj = nn.Conv2d(channels, self.attn_dim, 1)
        self.v_proj = nn.Conv2d(channels, channels, 1)
        self.out_proj = nn.Conv2d(channels, channels, 1)
        self.logit_scale = nn.Parameter(torch.tensor(math.sqrt(self.attn_dim)))
        # Zero-initialized residual gate ensures safe identity start.
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, chroma_feat, sar_feat, haze_mask):
        b, c, h, w = chroma_feat.shape
        ph, pw = min(h, self.pool_max), min(w, self.pool_max)
        if ph != h or pw != w:
            s_in = F.adaptive_avg_pool2d(sar_feat, (ph, pw))
            c_in = F.adaptive_avg_pool2d(chroma_feat, (ph, pw))
            m_in = F.adaptive_avg_pool2d(haze_mask, (ph, pw))
        else:
            s_in, c_in, m_in = sar_feat, chroma_feat, haze_mask

        s_norm = self.sar_norm(s_in)
        c_norm = self.chroma_norm(c_in)
        q = self.q_proj(s_norm).flatten(2)          # B x d x N
        k = self.k_proj(s_norm).flatten(2)          # B x d x N
        v = self.v_proj(c_norm).flatten(2)          # B x C x N
        clear = (1.0 - m_in).clamp(0.0, 1.0).flatten(2)  # B x 1 x N

        with torch.autocast(device_type=chroma_feat.device.type, enabled=False):
            qn = F.normalize(q.float(), dim=1)
            kn = F.normalize(k.float(), dim=1)
            sim = torch.bmm(qn.transpose(1, 2), kn)  # B x N x N in [-1, 1]
            # Confidence omega: best clear-region structural match per query pixel
            omega = (sim * clear.float()).amax(dim=-1, keepdim=True).clamp(0.0, 1.0)
            # Soft mask keys so hazy pixels attend preferentially to clear regions
            logits = sim * self.logit_scale.float().clamp(1.0, 50.0) + torch.log(clear.float().clamp_min(1e-4))
            attn = logits.softmax(dim=-1)
            retrieved = torch.bmm(attn, v.float().transpose(1, 2)) * omega
            retrieved = retrieved.transpose(1, 2).reshape(b, c, ph, pw).to(chroma_feat.dtype)

        if ph != h or pw != w:
            retrieved = F.interpolate(retrieved, size=(h, w), mode='bilinear', align_corners=False)
        return chroma_feat + self.gamma * haze_mask * self.out_proj(retrieved)


class CSAMBlock(nn.Module):
    """Color-Calibrated Self-Supervised Attention Module for single-stage RGB decoders.

    Learns an auxiliary color calibration projection W_color in R^{3xC} supervised
    against downsampled GT alongside transposed QKV color attention + DWConv3x3
    (Zhu et al., MCAF-Net, IEEE TGRS 2025 / arXiv:2503.17966, Fig. 4 & Eq. 3).
    """
    def __init__(self, channels, heads=4):
        super().__init__()
        self.heads = math.gcd(channels, heads)
        # Learnable color correction matrix W_color (3 x C) + bias
        self.color_cal = nn.Conv2d(channels, 3, 1)
        self.norm_qk = ChannelNorm(channels)
        self.norm_v = ChannelNorm(channels)
        self.qk_proj = nn.Conv2d(channels, channels * 2, 1)
        self.v_proj = nn.Conv2d(channels, channels, 1)
        self.v_dwconv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.alpha = nn.Parameter(torch.ones(self.heads, 1, 1))
        self.out_proj = nn.Conv2d(channels, channels, 1)
        self.ffn = GatedBlock(channels)

    def forward(self, x):
        b, c, h, w = x.shape
        rgb_aux = self.color_cal(x).sigmoid()
        q, k = self.qk_proj(self.norm_qk(x)).chunk(2, dim=1)
        v = self.v_proj(self.norm_v(x))
        v_local = self.v_dwconv(v)
        qh = q.reshape(b, self.heads, c // self.heads, h * w)
        kh = k.reshape(b, self.heads, c // self.heads, h * w)
        vh = v.reshape(b, self.heads, c // self.heads, h * w)
        with torch.autocast(device_type=x.device.type, enabled=False):
            qn = F.normalize(qh.float(), dim=-1)
            kn = F.normalize(kh.float(), dim=-1)
            attn = ((qn @ kn.transpose(-2, -1)) * self.alpha.float()).softmax(-1)
            z = (attn @ vh.float()).reshape(b, c, h, w).to(x.dtype)
        out = x + self.out_proj(z + v_local)
        return self.ffn(out), rgb_aux
