"""Unified model factory supporting E0-E7 controlled SAR-optical dehazing architectures."""
import torch
from torch import nn
import torch.nn.functional as F

from .color import rgb_to_ycbcr, ycbcr_to_rgb
from .modules import (
    ChannelAttention,
    CSAMBlock,
    LaplacianHighPass,
    MAFM,
    QualityFusion,
    SIBFFusion,
    SSCMChroma,
    blocks,
)


def _make_fusion(fusion_type, channels, sibf_mu_prior=-2.0, sibf_tau=0.5,
                 sibf_eps_min=0.05, sibf_eps_max=0.95):
    if fusion_type == 'quality':
        return QualityFusion(channels)
    if fusion_type == 'sibf':
        return SIBFFusion(channels, mu_prior=sibf_mu_prior, tau=sibf_tau,
                          eps_min=sibf_eps_min, eps_max=sibf_eps_max)
    raise ValueError(f'Unknown fusion_type: {fusion_type}')


def _validate_inputs(hazy, sar, sar_channels):
    if hazy.ndim != 4 or hazy.shape[1] != 3:
        raise ValueError('hazy must be Bx3xHxW')
    if sar.ndim != 4 or sar.shape[1] != sar_channels:
        raise ValueError(f'SAR must be Bx{sar_channels}xHxW')
    if hazy.shape[0] != sar.shape[0] or hazy.shape[-2:] != sar.shape[-2:]:
        raise ValueError('SAR and optical images must be registered with equal shapes')


class DualEncoder(nn.Module):
    """Shared multiscale optical + optional SAR encoder with pluggable fusion."""
    def __init__(self, widths, depth, sar_channels=1, use_sar=True,
                 sar_frequency_mode='all', fusion_type='quality',
                 sibf_mu_prior=-2.0, sibf_tau=0.5, sibf_eps_min=0.05, sibf_eps_max=0.95):
        super().__init__()
        self.use_sar = use_sar
        self.sar_frequency_mode = sar_frequency_mode
        self.high_pass = (LaplacianHighPass(sar_channels)
                          if (use_sar and sar_frequency_mode == 'high_only') else None)
        self.optical_stem = nn.Conv2d(3, widths[0], 3, padding=1)
        self.optical_blocks = nn.ModuleList([blocks(w, depth) for w in widths])
        self.optical_down = nn.ModuleList([nn.Conv2d(a, b, 3, 2, 1)
                                           for a, b in zip(widths, widths[1:])])
        if use_sar:
            self.sar_stem = nn.Conv2d(sar_channels, widths[0], 3, padding=1)
            self.sar_blocks = nn.ModuleList([blocks(w, depth) for w in widths])
            self.sar_down = nn.ModuleList([nn.Conv2d(a, b, 3, 2, 1)
                                           for a, b in zip(widths, widths[1:])])
            self.fusions = nn.ModuleList([
                _make_fusion(fusion_type, w, sibf_mu_prior, sibf_tau,
                             sibf_eps_min, sibf_eps_max)
                for w in widths
            ])
        else:
            self.sar_stem = None
            self.sar_blocks = None
            self.sar_down = None
            self.fusions = None

    def forward(self, hazy, sar):
        x = self.optical_stem(hazy)
        if self.use_sar:
            s_in = self.high_pass(sar) if self.high_pass is not None else sar
            s = self.sar_stem(s_in)
        else:
            s = None

        features, masks = [], []
        kl_total = hazy.new_zeros((), dtype=torch.float32)
        sar_last = None
        for i, optical_block in enumerate(self.optical_blocks):
            x = optical_block(x)
            if self.use_sar:
                s = self.sar_blocks[i](s)
                x, mask, kl = self.fusions[i](x, s)
                kl_total = kl_total + kl
                sar_last = s
            else:
                mask = x.new_zeros(x.shape[0], 1, *x.shape[-2:])
            features.append(x)
            masks.append(mask)
            if i < len(self.optical_down):
                x = self.optical_down[i](x)
                if self.use_sar:
                    s = self.sar_down[i](s)
        return x, features, masks, sar_last, kl_total / len(self.optical_blocks)


class StructureNet(nn.Module):
    """Stage 1: Recover optical luminance Y' with optional SAR guidance."""
    def __init__(self, widths, depth, sar_channels=1, use_sar=True,
                 sar_frequency_mode='all', fusion_type='quality',
                 sibf_mu_prior=-2.0, sibf_tau=0.5, sibf_eps_min=0.05, sibf_eps_max=0.95):
        super().__init__()
        self.use_sar = use_sar
        self.sar_frequency_mode = sar_frequency_mode
        self.encoder = DualEncoder(
            widths, depth, sar_channels=sar_channels, use_sar=use_sar,
            sar_frequency_mode=sar_frequency_mode, fusion_type=fusion_type,
            sibf_mu_prior=sibf_mu_prior, sibf_tau=sibf_tau,
            sibf_eps_min=sibf_eps_min, sibf_eps_max=sibf_eps_max,
        )
        self.context = ChannelAttention(widths[-1])
        self.up = nn.ModuleList([nn.Conv2d(widths[i + 1] + widths[i], widths[i], 1)
                                 for i in range(len(widths) - 1)])
        self.decoder = nn.ModuleList([blocks(w, depth) for w in widths[:-1]])
        self.out = nn.Conv2d(widths[0], 1, 3, padding=1)
        nn.init.normal_(self.out.weight, std=0.01)
        nn.init.zeros_(self.out.bias)

    @property
    def sar_stem(self):
        return self.encoder.sar_stem

    @property
    def optical_stem(self):
        return self.encoder.optical_stem

    def forward(self, hazy, sar):
        x, features, masks, sar_last, kl_loss = self.encoder(hazy, sar)
        x = self.context(x)
        for i in reversed(range(len(self.up))):
            x = F.interpolate(x, size=features[i].shape[-2:], mode='bilinear',
                              align_corners=False)
            x = self.decoder[i](self.up[i](torch.cat((x, features[i]), 1)))
        base_y = rgb_to_ycbcr(hazy)[:, :1].clamp(1e-4, 1 - 1e-4)
        gray = torch.sigmoid(torch.logit(base_y) + self.out(x))
        return gray, features, masks, sar_last, kl_loss


class ColorNet(nn.Module):
    """Stage 2: Conditional chrominance restoration from hazy RGB + recovered Y'."""
    def __init__(self, widths, depth, use_structure_features=True,
                 use_haze_in_color=True, color_fusion='add',
                 use_sscm=False, sscm_pool_max=32, gamut_map=True):
        super().__init__()
        self.use_structure_features = use_structure_features
        self.use_haze_in_color = use_haze_in_color
        self.color_fusion = color_fusion
        self.use_sscm = use_sscm
        self.gamut_map = gamut_map
        self.stem = nn.Conv2d(7, widths[0], 3, padding=1)
        self.encoder = nn.ModuleList([blocks(w, depth) for w in widths])
        if use_structure_features:
            if color_fusion == 'add':
                self.guidance = nn.ModuleList([nn.Conv2d(w, w, 1) for w in widths])
            elif color_fusion == 'mafm':
                self.guidance = nn.ModuleList([MAFM(w) for w in widths])
            else:
                raise ValueError(f'Unknown color_fusion: {color_fusion}')
        else:
            self.guidance = None
        self.down = nn.ModuleList([nn.Conv2d(a, b, 3, 2, 1)
                                   for a, b in zip(widths, widths[1:])])
        self.context = ChannelAttention(widths[-1])
        self.sscm = SSCMChroma(widths[-1], pool_max=sscm_pool_max) if use_sscm else None
        self.up = nn.ModuleList([nn.Conv2d(widths[i + 1] + widths[i], widths[i], 1)
                                 for i in range(len(widths) - 1)])
        self.decoder = nn.ModuleList([blocks(w, depth) for w in widths[:-1]])
        self.out = nn.Conv2d(widths[0], 2, 3, padding=1)
        nn.init.normal_(self.out.weight, std=0.01)
        nn.init.zeros_(self.out.bias)

    def forward(self, hazy, gray, features, haze, sar_bottleneck=None, haze_bottleneck=None):
        base_chroma = rgb_to_ycbcr(hazy)[:, 1:]
        haze_in = haze if self.use_haze_in_color else torch.zeros_like(haze)
        x = self.stem(torch.cat((hazy, gray, base_chroma, haze_in), 1))
        skips = []
        for i, block in enumerate(self.encoder):
            if self.use_structure_features:
                if self.color_fusion == 'mafm':
                    x = self.guidance[i](x, features[i])
                else:
                    x = x + self.guidance[i](features[i])
            x = block(x)
            skips.append(x)
            if i < len(self.down):
                x = self.down[i](x)
        x = self.context(x)
        if self.sscm is not None and sar_bottleneck is not None:
            hb = haze_bottleneck if haze_bottleneck is not None else F.interpolate(
                haze, size=x.shape[-2:], mode='area')
            x = self.sscm(x, sar_bottleneck, hb)
        for i in reversed(range(len(self.up))):
            x = F.interpolate(x, size=skips[i].shape[-2:], mode='bilinear',
                              align_corners=False)
            x = self.decoder[i](self.up[i](torch.cat((x, skips[i]), 1)))
        chroma = base_chroma + 0.5 * torch.tanh(self.out(x))
        rgb, gamut_scale = ycbcr_to_rgb(gray, chroma, gamut_map=self.gamut_map, return_scale=True)
        return rgb, gamut_scale


class SingleStageDehazer(nn.Module):
    """Single-stage architectures: E0 (optical_rgb), E1 (sar_rgb), E2 (sar_rgb_csam), E3 (sar_parallel_ycc)."""
    def __init__(self, width=32, depth=2, sar_channels=1, use_sar=True,
                 sar_frequency_mode='all', fusion_type='quality',
                 use_csam=False, parallel_ycc=False, gamut_map=True,
                 sibf_mu_prior=-2.0, sibf_tau=0.5, sibf_eps_min=0.05, sibf_eps_max=0.95):
        super().__init__()
        if width < 4 or depth < 1 or sar_channels < 1:
            raise ValueError('width >= 4, depth >= 1, sar_channels >= 1 required')
        self.sar_channels = sar_channels
        self.use_sar = use_sar
        self.use_csam = use_csam
        self.parallel_ycc = parallel_ycc
        self.gamut_map = gamut_map
        widths = [width, width * 2, width * 4]
        self.encoder = DualEncoder(
            widths, depth, sar_channels=sar_channels, use_sar=use_sar,
            sar_frequency_mode=sar_frequency_mode, fusion_type=fusion_type,
            sibf_mu_prior=sibf_mu_prior, sibf_tau=sibf_tau,
            sibf_eps_min=sibf_eps_min, sibf_eps_max=sibf_eps_max,
        )
        self.context = ChannelAttention(widths[-1])
        self.up = nn.ModuleList([nn.Conv2d(widths[i + 1] + widths[i], widths[i], 1)
                                 for i in range(len(widths) - 1)])
        self.decoder = nn.ModuleList([blocks(w, depth) for w in widths[:-1]])
        self.csam = (nn.ModuleList([CSAMBlock(w) for w in widths[:-1]])
                     if use_csam else None)
        if parallel_ycc:
            self.out_y = nn.Conv2d(widths[0], 1, 3, padding=1)
            self.out_chroma = nn.Conv2d(widths[0], 2, 3, padding=1)
            for head in (self.out_y, self.out_chroma):
                nn.init.normal_(head.weight, std=0.01)
                nn.init.zeros_(head.bias)
        else:
            self.out_rgb = nn.Conv2d(widths[0], 3, 3, padding=1)
            nn.init.normal_(self.out_rgb.weight, std=0.01)
            nn.init.zeros_(self.out_rgb.bias)

    def parameter_groups(self):
        return [{'params': self.parameters(), 'name': 'backbone'}]

    def set_phase(self, phase):
        for p in self.parameters():
            p.requires_grad_(True)

    def forward(self, hazy, sar, detach_structure=False, teacher_gray=None,
                teacher_ratio=0.0, structure_only=False):
        _validate_inputs(hazy, sar, self.sar_channels)
        x, features, masks, _, kl_loss = self.encoder(hazy, sar)
        x = self.context(x)
        aux_rgb = []
        for i in reversed(range(len(self.up))):
            x = F.interpolate(x, size=features[i].shape[-2:], mode='bilinear',
                              align_corners=False)
            x = self.decoder[i](self.up[i](torch.cat((x, features[i]), 1)))
            if self.csam is not None:
                x, rgb_aux = self.csam[i](x)
                aux_rgb.append(rgb_aux)
        if self.parallel_ycc:
            base_ycc = rgb_to_ycbcr(hazy)
            base_y = base_ycc[:, :1].clamp(1e-4, 1 - 1e-4)
            base_chroma = base_ycc[:, 1:]
            gray = torch.sigmoid(torch.logit(base_y) + self.out_y(x))
            chroma = base_chroma + 0.5 * torch.tanh(self.out_chroma(x))
            rgb, gamut_scale = ycbcr_to_rgb(gray, chroma, gamut_map=self.gamut_map, return_scale=True)
        else:
            base_rgb = hazy.clamp(1e-4, 1 - 1e-4)
            rgb = torch.sigmoid(torch.logit(base_rgb) + self.out_rgb(x))
            gray = rgb_to_ycbcr(rgb)[:, :1]
            gamut_scale = torch.ones_like(gray)
        return {
            'rgb': rgb,
            'gray': gray,
            'chroma': rgb_to_ycbcr(rgb)[:, 1:],
            'haze': masks[0],
            'haze_pyramid': masks,
            'aux_kl': kl_loss,
            'aux_rgb': aux_rgb,
            'gamut_scale': gamut_scale,
        }


class SARGrayColor(nn.Module):
    """Two-stage Y' -> CbCr architecture (E4, E4r, E5, E6, E7, E_final)."""
    def __init__(self, width=32, depth=2, sar_channels=1, use_sar=True,
                 use_structure_features=True, use_haze_in_color=True,
                 sar_frequency_mode='all', fusion_type='quality',
                 color_fusion='add', use_sscm=False, sscm_pool_max=32,
                 gamut_map=True, sibf_mu_prior=-2.0, sibf_tau=0.5,
                 sibf_eps_min=0.05, sibf_eps_max=0.95):
        super().__init__()
        if width < 4 or depth < 1 or sar_channels < 1:
            raise ValueError('width >= 4, depth >= 1, sar_channels >= 1 required')
        self.sar_channels = sar_channels
        self.use_sar = use_sar
        self.sar_frequency_mode = sar_frequency_mode
        widths = [width, width * 2, width * 4]
        self.structure = StructureNet(
            widths, depth, sar_channels=sar_channels, use_sar=use_sar,
            sar_frequency_mode=sar_frequency_mode, fusion_type=fusion_type,
            sibf_mu_prior=sibf_mu_prior, sibf_tau=sibf_tau,
            sibf_eps_min=sibf_eps_min, sibf_eps_max=sibf_eps_max,
        )
        self.colorizer = ColorNet(
            widths, depth, use_structure_features=use_structure_features,
            use_haze_in_color=use_haze_in_color, color_fusion=color_fusion,
            use_sscm=use_sscm, sscm_pool_max=sscm_pool_max, gamut_map=gamut_map,
        )

    def parameter_groups(self):
        return [
            {'params': self.structure.parameters(), 'name': 'structure'},
            {'params': self.colorizer.parameters(), 'name': 'colorizer'},
        ]

    def set_phase(self, phase):
        for parameter in self.structure.parameters():
            parameter.requires_grad_(phase != 'color')
        for parameter in self.colorizer.parameters():
            parameter.requires_grad_(phase != 'gray')

    def forward(self, hazy, sar, detach_structure=False, teacher_gray=None,
                teacher_ratio=0.0, structure_only=False):
        _validate_inputs(hazy, sar, self.sar_channels)
        gray, features, masks, sar_bottleneck, kl_loss = self.structure(hazy, sar)
        if structure_only:
            return {'gray': gray, 'haze': masks[0], 'haze_pyramid': masks,
                    'aux_kl': kl_loss, 'aux_rgb': [], 'gamut_scale': torch.ones_like(gray)}
        color_gray = gray.detach() if detach_structure else gray
        color_features = [f.detach() for f in features] if detach_structure else features
        color_haze = masks[0].detach() if detach_structure else masks[0]
        color_haze_bot = masks[-1].detach() if detach_structure else masks[-1]
        color_sar_bot = (sar_bottleneck.detach()
                         if (detach_structure and sar_bottleneck is not None) else sar_bottleneck)
        if teacher_gray is not None:
            if not self.training or not 0 <= teacher_ratio <= 1:
                raise ValueError('Teacher guidance is training-only; ratio must be in [0,1]')
            color_gray = torch.lerp(color_gray, teacher_gray.detach(), teacher_ratio)
        rgb, gamut_scale = self.colorizer(
            hazy, color_gray, color_features, color_haze,
            sar_bottleneck=color_sar_bot, haze_bottleneck=color_haze_bot,
        )
        return {
            'rgb': rgb,
            'gray': gray,
            'chroma': rgb_to_ycbcr(rgb)[:, 1:],
            'haze': masks[0],
            'haze_pyramid': masks,
            'aux_kl': kl_loss,
            'aux_rgb': [],
            'gamut_scale': gamut_scale,
        }


def build_model(model_cfg):
    """Instantiate any controlled thesis architecture from a config dict."""
    cfg = dict(model_cfg)
    arch = cfg.pop('arch', 'sar_twostage_ycc')
    if arch == 'optical_rgb':
        cfg['use_sar'] = False
        allowed = ('width', 'depth', 'sar_channels', 'use_sar', 'sar_frequency_mode',
                   'fusion_type', 'sibf_mu_prior', 'sibf_tau', 'sibf_eps_min', 'sibf_eps_max')
        return SingleStageDehazer(**{k: v for k, v in cfg.items() if k in allowed},
                                  use_csam=False, parallel_ycc=False)
    if arch == 'sar_rgb':
        allowed = ('width', 'depth', 'sar_channels', 'use_sar', 'sar_frequency_mode',
                   'fusion_type', 'sibf_mu_prior', 'sibf_tau', 'sibf_eps_min', 'sibf_eps_max')
        return SingleStageDehazer(**{k: v for k, v in cfg.items() if k in allowed},
                                  use_csam=False, parallel_ycc=False)
    if arch == 'sar_rgb_csam':
        allowed = ('width', 'depth', 'sar_channels', 'use_sar', 'sar_frequency_mode',
                   'fusion_type', 'sibf_mu_prior', 'sibf_tau', 'sibf_eps_min', 'sibf_eps_max')
        return SingleStageDehazer(**{k: v for k, v in cfg.items() if k in allowed},
                                  use_csam=True, parallel_ycc=False)
    if arch == 'sar_parallel_ycc':
        allowed = ('width', 'depth', 'sar_channels', 'use_sar', 'sar_frequency_mode',
                   'fusion_type', 'gamut_map', 'sibf_mu_prior', 'sibf_tau',
                   'sibf_eps_min', 'sibf_eps_max')
        return SingleStageDehazer(**{k: v for k, v in cfg.items() if k in allowed},
                                  use_csam=False, parallel_ycc=True)
    if arch == 'sar_twostage_ycc':
        allowed = ('width', 'depth', 'sar_channels', 'use_sar', 'use_structure_features',
                   'use_haze_in_color', 'sar_frequency_mode', 'fusion_type', 'color_fusion',
                   'use_sscm', 'sscm_pool_max', 'gamut_map', 'sibf_mu_prior', 'sibf_tau',
                   'sibf_eps_min', 'sibf_eps_max')
        return SARGrayColor(**{k: v for k, v in cfg.items() if k in allowed})
    raise ValueError(f'Unsupported model.arch: {arch}')
