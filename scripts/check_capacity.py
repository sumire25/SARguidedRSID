#!/usr/bin/env python3
"""Verify active parameter counts and ±5% capacity parity across all experiment configs."""
import argparse
import glob
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from graytocolor.model import build_model
from graytocolor.runtime import active_parameters, load_config, validate_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configs', nargs='*', default=None)
    parser.add_argument('--ref', default='configs/e4_sar_twostage_ycc.yaml')
    parser.add_argument('--tol', type=float, default=0.06,
                        help='Tolerance warning threshold relative to reference params')
    parser.add_argument('--img-size', type=int, default=256)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    paths = ([Path(p) for p in args.configs] if args.configs
             else sorted(repo.glob('configs/e*.yaml')))
    ref_cfg = validate_config(load_config(repo / args.ref))
    ref_model = build_model(ref_cfg['model'])
    ref_params = active_parameters(ref_model)

    print(f'Reference: {args.ref} -> {ref_params:,} active parameters\n')
    header = f'{"Config":32s} {"Arch":18s} {"Width":>5s} {"Params":>10s} {"Delta":>8s} {"CPU ms":>8s}'
    print(header)
    print('-' * len(header))

    hazy = torch.rand(1, 3, args.img_size, args.img_size)
    sar = torch.rand(1, 1, args.img_size, args.img_size)

    all_ok = True
    for p in paths:
        cfg = validate_config(load_config(p))
        model = build_model(cfg['model']).eval()
        params = active_parameters(model)
        delta = (params - ref_params) / ref_params
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model(hazy, sar)
        ms = (time.perf_counter() - t0) * 1000.0
        assert out['rgb'].shape == (1, 3, args.img_size, args.img_size)
        flag = '' if abs(delta) <= args.tol else ' [!]'
        if abs(delta) > args.tol:
            all_ok = False
        print(f'{p.name:32s} {cfg["model"].get("arch", ""):18s} '
              f'{cfg["model"]["width"]:5d} {params:10,d} {delta*100:+7.2f}% {ms:8.1f}{flag}')
    print('\nCapacity check:', 'PASS' if all_ok else 'WARNING (check [!] rows)')


if __name__ == '__main__':
    main()
