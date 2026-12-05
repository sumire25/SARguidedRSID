#!/usr/bin/env python3
"""Plot Train vs. Val loss and convergence curves from metrics.jsonl or results_light_*.zip."""
import argparse
import json
from pathlib import Path
import zipfile

import matplotlib.pyplot as plt


def load_history(path):
    p = Path(path)
    if p.suffix.lower() == '.zip':
        with zipfile.ZipFile(p) as zf:
            names = [n for n in zf.namelist() if n.endswith('metrics.jsonl')]
            if not names:
                raise FileNotFoundError(f'No metrics.jsonl inside {p}')
            lines = zf.read(names[0]).decode().splitlines()
        label = p.stem.replace('results_light_', '')
    elif p.is_dir():
        matches = list(p.rglob('metrics.jsonl'))
        if not matches:
            raise FileNotFoundError(f'No metrics.jsonl under {p}')
        lines = matches[0].read_text().splitlines()
        label = p.name
    else:
        lines = p.read_text().splitlines()
        label = p.parent.name
    return label, [json.loads(line) for line in lines if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', help='metrics.jsonl files, run dirs, or results_light_*.zip')
    parser.add_argument('--out', default='train_vs_val_curves.png')
    args = parser.parse_args()

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), dpi=160)
    ax_loss, ax_psnr, ax_de00, ax_yssim = axes.ravel()

    for inp in args.inputs:
        label, hist = load_history(inp)
        ep_all = [r['epoch'] for r in hist]
        val_rows = [r for r in hist if r.get('val')]
        ep_val = [r['epoch'] for r in val_rows]

        # Plot exact train/total vs val/total if logged; otherwise exact RGB L1 (train/rgb vs val/mae)
        has_val_total = any('total' in r['val'] for r in val_rows)
        if has_val_total:
            line, = ax_loss.plot(ep_all, [r['train']['total'] for r in hist],
                                 linestyle='--', alpha=0.75, label=f'{label} train')
            ax_loss.plot(ep_val, [r['val']['total'] for r in val_rows],
                         marker='o', markersize=3.5, color=line.get_color(), label=f'{label} val')
            ax_loss.set_ylabel('Total Loss')
            ax_loss.set_title('Train vs. Validation Total Loss')
        else:
            line, = ax_loss.plot(ep_all, [r['train']['rgb'] for r in hist],
                                 linestyle='--', alpha=0.75, label=f'{label} train RGB L1')
            ax_loss.plot(ep_val, [r['val']['mae'] for r in val_rows],
                         marker='o', markersize=3.5, color=line.get_color(), label=f'{label} val RGB L1')
            ax_loss.set_ylabel('RGB L1 Loss (MAE)')
            ax_loss.set_title('Train vs. Validation RGB L1 Loss')

        if ep_val:
            ax_psnr.plot(ep_val, [r['val']['psnr'] for r in val_rows],
                         marker='o', markersize=3.5, color=line.get_color(), label=label)
            if 'ciede2000' in val_rows[0]['val']:
                ax_de00.plot(ep_val, [r['val']['ciede2000'] for r in val_rows],
                             marker='o', markersize=3.5, color=line.get_color(), label=label)
            y_key = 'final_y_ssim' if 'final_y_ssim' in val_rows[0]['val'] else 'ssim'
            ax_yssim.plot(ep_val, [r['val'][y_key] for r in val_rows],
                          marker='o', markersize=3.5, color=line.get_color(), label=label)

    ax_psnr.set_title('Validation PSNR (dB) ↑')
    ax_psnr.set_ylabel('PSNR (dB)')
    ax_de00.set_title('Validation Color Error CIEDE2000 ↓')
    ax_de00.set_ylabel('CIEDE2000')
    ax_yssim.set_title("Validation Final-Y' SSIM ↑")
    ax_yssim.set_ylabel("Final-Y' SSIM")

    for ax in axes.ravel():
        ax.set_xlabel('Epoch')
        ax.grid(True, alpha=0.25)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    out = Path(args.out)
    fig.savefig(out, bbox_inches='tight')
    print(f'Saved curve plot to {out}')


if __name__ == '__main__':
    main()
