"""Unified multi-domain, chromatic-covariance, spectral-angle, and VIB losses."""
import math
import torch
from torch import nn
import torch.nn.functional as F

from .color import rgb_to_ycbcr
from .metrics import ssim


def edge_loss(pred, target):
    return (F.l1_loss(pred[..., 1:, :] - pred[..., :-1, :],
                      target[..., 1:, :] - target[..., :-1, :])
            + F.l1_loss(pred[..., :, 1:] - pred[..., :, :-1],
                        target[..., :, 1:] - target[..., :, :-1])) / 2


def frequency_loss(pred, target):
    # Compare complex spectra (including phase), not magnitude alone.
    difference = torch.fft.rfft2(pred.float(), norm='ortho') - torch.fft.rfft2(target.float(), norm='ortho')
    return difference.abs().mean()


def sam_loss(pred, target, eps=1e-6):
    """Differentiable RGB Spectral Angle Mapper loss in radians (IB-HFN Eq. 8)."""
    p = pred.float().clamp(0.0, 1.0)
    t = target.float().clamp(0.0, 1.0)
    dot = (p * t).sum(dim=1)
    denom = p.norm(dim=1) * t.norm(dim=1) + eps
    cos_sim = (dot / denom).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos_sim).mean()


def dws_kl_scale(epoch_index, total_epochs, warmup_epochs=2):
    """Dynamic Weight Scheduling (IB-HFN Sec. III-C2): 0 during warmup, cosine ramp to 1."""
    if epoch_index < warmup_epochs:
        return 0.0
    span = max(1, total_epochs - warmup_epochs)
    progress = min(1.0, (epoch_index - warmup_epochs + 1) / span)
    return 0.5 * (1.0 - math.cos(math.pi * progress))


class RestorationLoss(nn.Module):
    def __init__(self, weights, use_sar=True):
        super().__init__()
        self.weights = weights
        self.use_sar = use_sar

    def forward(self, output, hazy, target, phase='joint', sar_available=None,
                is_clean=None, kl_scale=1.0):
        # All reconstruction terms are computed in fp32, even under AMP.
        with torch.autocast(device_type=target.device.type, enabled=False):
            target = target.float()
            target_ycc = rgb_to_ycbcr(target)
            target_y = target_ycc[:, :1]
            target_cb, target_cr = target_ycc[:, 1:2], target_ycc[:, 2:3]
            gray = output['gray'].float()
            terms = {}

            if phase != 'color':
                terms['gray'] = F.l1_loss(gray, target_y)
                terms['gray_ssim'] = (1 - ssim(gray, target_y)).mean()
                terms['edge'] = edge_loss(gray, target_y)
                if self.use_sar and self.weights.get('gate', 0.0) > 0:
                    proxy = ((hazy.float() - target).abs().mean(1, keepdim=True)
                             / self.weights['gate_difference_scale']).clamp(0, 1).detach()
                    gate_losses = []
                    for mask in output['haze_pyramid']:
                        label = F.interpolate(proxy, size=mask.shape[-2:], mode='area')
                        loss = F.binary_cross_entropy(mask.float().clamp(1e-6, 1 - 1e-6),
                                                      label, reduction='none')
                        if sar_available is not None:
                            weight = sar_available.float()
                            loss = (loss * weight).sum() / (weight.sum() * loss.shape[-2] * loss.shape[-1]).clamp_min(1)
                        else:
                            loss = loss.mean()
                        gate_losses.append(loss)
                    terms['gate'] = torch.stack(gate_losses).mean()

            if phase != 'gray':
                rgb = output['rgb'].float()
                pred_ycc = rgb_to_ycbcr(rgb)
                pred_y = pred_ycc[:, :1]
                pred_cb, pred_cr = pred_ycc[:, 1:2], pred_ycc[:, 2:3]
                terms['rgb'] = F.l1_loss(rgb, target)
                if self.weights.get('use_ccl', False):
                    # ICLR Luminance-Guided Error Correction + Inter-Chroma Covariance (Eqs. 9-14)
                    e_y = (pred_y - target_y).abs().detach()
                    w_cb = 1.0 + e_y.mean()
                    w_cr = 1.0 + e_y.std(unbiased=False)
                    terms['chroma'] = 0.5 * (
                        w_cb * F.l1_loss(pred_cb, target_cb)
                        + w_cr * F.l1_loss(pred_cr, target_cr)
                    )
                    if self.weights.get('cov', 0.0) > 0:
                        cov_pred = (pred_cb * pred_cr).mean(dim=(1, 2, 3))
                        cov_gt = (target_cb * target_cr).mean(dim=(1, 2, 3))
                        terms['cov'] = (cov_pred - cov_gt).square().mean()
                else:
                    terms['chroma'] = F.l1_loss(pred_ycc[:, 1:], target_ycc[:, 1:])

                terms['rgb_ssim'] = (1 - ssim(rgb, target)).mean()
                if self.weights.get('frequency', 0.0) > 0:
                    terms['frequency'] = frequency_loss(rgb, target)
                if self.weights.get('sam', 0.0) > 0:
                    terms['sam'] = sam_loss(rgb, target)
                if self.weights.get('csam_aux', 0.0) > 0 and output.get('aux_rgb'):
                    aux_losses = []
                    for rgb_aux in output['aux_rgb']:
                        t_down = F.interpolate(target, size=rgb_aux.shape[-2:], mode='area')
                        aux_losses.append(F.l1_loss(rgb_aux.float(), t_down))
                    terms['csam_aux'] = torch.stack(aux_losses).mean()

            if self.weights.get('kl', 0.0) > 0 and output.get('aux_kl') is not None:
                terms['kl'] = output['aux_kl'].float() * float(kl_scale)

            if self.weights.get('identity', 0.0) > 0 and is_clean is not None and phase != 'gray':
                clean_mask = is_clean.float().view(-1, 1, 1, 1)
                if clean_mask.any():
                    pred_rgb = output['rgb'].float()
                    diff = (pred_rgb - hazy.float()).abs() * clean_mask
                    terms['identity'] = diff.sum() / (
                        clean_mask.sum() * diff.shape[1] * diff.shape[2] * diff.shape[3]
                    ).clamp_min(1)
                else:
                    terms['identity'] = gray.new_zeros(())

            total = sum(float(self.weights[name]) * value
                        for name, value in terms.items() if name in self.weights)
        return total, {name: value.detach().item() for name, value in terms.items()}
