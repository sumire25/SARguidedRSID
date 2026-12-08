"""Zero-retraining paired SAR perturbation & clear-sky misguidance stress test.

Directly evaluates DehazeMamba's documented failure modes (Zhao et al., Sec. VI-A,
Fig. 16: SAR noise and geometric misalignment) plus clear-sky identity preservation
on identical optical inputs and GT targets across all architectures.
"""
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F

from .data import dataset_options, load_rgb, load_sar, paired_records
from .inference import predict
from .metrics import image_metrics


def shift_tensor(tensor, dy, dx):
    """Translate BxCxHxW tensor by (dy, dx) pixels using replicate border padding (no wrap)."""
    _, _, h, w = tensor.shape
    pad_l, pad_r = max(0, dx), max(0, -dx)
    pad_t, pad_b = max(0, dy), max(0, -dy)
    padded = F.pad(tensor, (pad_l, pad_r, pad_t, pad_b), mode='replicate')
    top = pad_t - dy
    left = pad_l - dx
    return padded[:, :, top:top + h, left:left + w]


def add_deterministic_noise(sar, sigma, seed):
    gen = torch.Generator(device='cpu').manual_seed(int(seed))
    noise = torch.randn(sar.shape, generator=gen, dtype=torch.float32).to(sar.device)
    return (sar.float() + sigma * noise).clamp(0.0, 1.0).to(sar.dtype)


def add_gamma_speckle(sar, looks, seed):
    """Multiplicative L-look Gamma speckle (mean=1, var=1/L), modeling un-denoised Sentinel-1 SAR."""
    gen = torch.Generator(device='cpu').manual_seed(int(seed))
    # Sum of L unit-mean exponential variates divided by L follows Gamma(L, L)
    u = torch.rand((int(looks), *sar.shape), generator=gen, dtype=torch.float32).clamp_min(1e-7)
    speckle = (-torch.log(u)).mean(dim=0).to(sar.device)
    return (sar.float() * speckle).clamp(0.0, 1.0).to(sar.dtype)


@torch.inference_mode()
def run_stress_test(model, config, data_root, output_dir, device,
                    max_images=200, clear_images=100, seed=42, tile_size=0, overlap=32):
    """Run paired 8-condition SAR stress test and save stress_test.json + negative_eval.json."""
    model.eval()
    records = paired_records(data_root, 'test', require_gt=True)
    # Deterministic evenly spaced subsample across full test partition
    if max_images and len(records) > max_images:
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(records)), max_images))
        subset = [records[i] for i in indices]
    else:
        subset = records

    sar_opts = dataset_options(config)
    n = len(subset)
    # Balanced directional shifts across images: right, left, down, up
    directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]
    conditions = [
        'clean_sar',
        'sar_noise_003',
        'sar_noise_010',
        'sar_speckle_4look',
        'sar_speckle_1look',
        'sar_shift_2px',
        'sar_shift_4px',
        'sar_permuted',
        'sar_zero',
    ]
    accum = {c: {} for c in conditions}

    for idx, rec in enumerate(subset):
        hazy = load_rgb(rec['hazy'])[None].to(device)
        gt = load_rgb(rec['GT'])[None].to(device)
        sar = load_sar(rec['SAR'], *sar_opts.values())[None].to(device)
        # Deterministic derangement (idx + 1) % n -> guaranteed different scene's SAR
        perm_rec = subset[(idx + 1) % n]
        sar_perm = load_sar(perm_rec['SAR'], *sar_opts.values())[None].to(device)
        if sar_perm.shape[-2:] != sar.shape[-2:]:
            sar_perm = F.interpolate(sar_perm, size=sar.shape[-2:], mode='bilinear', align_corners=False)

        dy, dx = directions[idx % len(directions)]
        sar_variants = {
            'clean_sar': sar,
            'sar_noise_003': add_deterministic_noise(sar, 0.03, seed * 10000 + idx),
            'sar_noise_010': add_deterministic_noise(sar, 0.10, seed * 20000 + idx),
            'sar_speckle_4look': add_gamma_speckle(sar, 4, seed * 30000 + idx),
            'sar_speckle_1look': add_gamma_speckle(sar, 1, seed * 40000 + idx),
            'sar_shift_2px': shift_tensor(sar, dy * 2, dx * 2),
            'sar_shift_4px': shift_tensor(sar, dy * 4, dx * 4),
            'sar_permuted': sar_perm,
            'sar_zero': torch.zeros_like(sar),
        }

        for cname, sar_in in sar_variants.items():
            pred = predict(model, hazy, sar_in, tile_size=tile_size, overlap=overlap)
            m = image_metrics(pred['rgb'], gt, pred['gray'], pred.get('gamut_scale'))
            for k, v in m.items():
                accum[cname][k] = accum[cname].get(k, 0.0) + v.item()

    summary = {}
    for cname in conditions:
        summary[cname] = {k: v / n for k, v in accum[cname].items()}

    # Clear-sky negative evaluation (feed clean GT optical + matching SAR)
    clear_subset = subset[:min(clear_images, n)]
    clear_accum = {}
    for rec in clear_subset:
        gt = load_rgb(rec['GT'])[None].to(device)
        sar = load_sar(rec['SAR'], *sar_opts.values())[None].to(device)
        pred = predict(model, gt, sar, tile_size=tile_size, overlap=overlap)
        m = image_metrics(pred['rgb'], gt, pred['gray'], pred.get('gamut_scale'))
        for k, v in m.items():
            clear_accum[k] = clear_accum.get(k, 0.0) + v.item()
    n_clear = len(clear_subset)
    clear_mean = {k: v / n_clear for k, v in clear_accum.items()}
    summary['clean_optical_maa'] = clear_mean

    # Compute delta degradation relative to clean_sar for immediate thesis tables
    deltas = {}
    base = summary['clean_sar']
    for cname in conditions[1:]:
        deltas[cname] = {
            'delta_psnr': summary[cname]['psnr'] - base['psnr'],
            'delta_final_y_ssim': summary[cname]['final_y_ssim'] - base['final_y_ssim'],
            'delta_ciede2000': summary[cname]['ciede2000'] - base['ciede2000'],
            'delta_chroma_mae': summary[cname]['chroma_mae'] - base['chroma_mae'],
        }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stress_report = {
        'samples_evaluated': n,
        'clear_samples_evaluated': n_clear,
        'seed': seed,
        'conditions': summary,
        'deltas_vs_clean_sar': deltas,
    }
    (out_dir / 'stress_test.json').write_text(json.dumps(stress_report, indent=2, allow_nan=False) + '\n')

    # Backward-compatible negative_eval.json
    neg_report = {
        'samples_evaluated': n_clear,
        'mean_absolute_alteration_maa': clear_mean['mae'],
        'clean_ciede2000': clear_mean['ciede2000'],
        'clean_chroma_mae': clear_mean['chroma_mae'],
        'clean_final_y_ssim': clear_mean['final_y_ssim'],
        'description': 'Clear-sky alteration when feeding haze-free GT optical + matching SAR. Lower MAE/CIEDE2000 is better.',
    }
    (out_dir / 'negative_eval.json').write_text(json.dumps(neg_report, indent=2, allow_nan=False) + '\n')
    return stress_report, neg_report
