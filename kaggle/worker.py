#!/usr/bin/env python3
"""Unified single-GPU Kaggle worker for parallel SAR-guided RSID thesis experiments.

Handles:
1. Repository checkout at one immutable commit (branch: thesis-framework)
2. MRSHaze discovery + optional --resume checkpoint chaining (for 150-epoch runs)
3. Training (with live Weights & Biases logging + graceful offline fallback)
4. Full 2,000-image float test evaluation (+ 5 representative sample visuals)
5. 8-condition paired SAR perturbation & clear-sky MAA stress test
6. Automatic <2 MB results_light_<exp>_s<seed>.zip bundle for easy collection
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile


def find_mrshaze_root(candidates=None):
    if candidates is None:
        candidates = [
            Path('/kaggle/input/datasets/markosumire/mrshaze/MRSHaze'),
            Path('/kaggle/input/datasets/markosumire/mrshaze'),
            Path('/kaggle/input/mrshaze/MRSHaze'),
            Path('/kaggle/input/mrshaze'),
            Path('/kaggle/input/MRSHaze'),
        ]
    for p in candidates:
        if (p / 'test').is_dir() and (p / 'train').is_dir():
            return p
        if (p / 'MRSHaze' / 'test').is_dir() and (p / 'MRSHaze' / 'train').is_dir():
            return p / 'MRSHaze'
    input_dir = Path('/kaggle/input')
    if input_dir.is_dir():
        for p in input_dir.rglob('test'):
            if p.is_dir() and (p.parent / 'train').is_dir():
                return p.parent
    raise FileNotFoundError('Could not locate valid MRSHaze dataset under /kaggle/input')


def setup_repository(repo_url, branch, repo_dir):
    repo_dir = Path(repo_dir)
    if not (repo_dir / '.git').is_dir():
        print(f'Cloning {repo_url} (branch: {branch}) into {repo_dir}...', flush=True)
        cmd = ['git', 'clone', '--depth', '1']
        if branch:
            cmd.extend(['--branch', branch])
        cmd.extend([repo_url, str(repo_dir)])
        subprocess.run(cmd, check=True)
    else:
        print(f'Updating {repo_dir} to latest {branch}...', flush=True)
        subprocess.run(['git', 'fetch', '--depth', '1', 'origin', branch], cwd=repo_dir, check=True)
        subprocess.run(['git', 'checkout', branch], cwd=repo_dir, check=True)
        subprocess.run(['git', 'reset', '--hard', f'origin/{branch}'], cwd=repo_dir, check=True)
    git_hash = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo_dir).decode().strip()
    print(f'Repository ready at commit {git_hash} (branch: {branch})', flush=True)
    return repo_dir, git_hash


def save_sample_visuals(model, config, data_root, visuals_dir, device, count=12):
    """Save deterministic paired visuals (hazy, sar, pred, gt) + perturbed/clear showcase maps."""
    import numpy as np
    from PIL import Image
    import torch

    from graytocolor.data import dataset_options, load_rgb, load_sar, paired_records
    from graytocolor.inference import predict
    from graytocolor.stress_test import add_deterministic_noise, add_gamma_speckle

    def _write_png(tensor, path):
        arr = tensor.detach().float().clamp(0, 1).cpu().numpy()
        arr = np.rint(arr.transpose(1, 2, 0) * 255).astype(np.uint8)
        Image.fromarray(arr[..., 0] if arr.shape[-1] == 1 else arr).save(path)

    visuals_dir = Path(visuals_dir)
    visuals_dir.mkdir(parents=True, exist_ok=True)
    records = paired_records(data_root, 'test', require_gt=True)
    step = max(1, len(records) // count)
    picked = [records[i * step] for i in range(min(count, len(records)))]
    sar_opts = dataset_options(config)
    saved = []
    with torch.inference_mode():
        for idx, rec in enumerate(picked):
            hazy = load_rgb(rec['hazy'])[None].to(device)
            sar = load_sar(rec['SAR'], *sar_opts.values())[None].to(device)
            gt = load_rgb(rec['GT'])[None].to(device)
            pred = predict(model, hazy, sar)
            stem = rec['id']
            _write_png(pred['rgb'][0], visuals_dir / f'pred_{stem}.png')
            shutil.copy2(rec['hazy'], visuals_dir / f'hazy_{stem}.png')
            shutil.copy2(rec['SAR'], visuals_dir / f'sar_{stem}.png')
            shutil.copy2(rec['GT'], visuals_dir / f'gt_{stem}.png')
            # Save clear-sky & perturbed-SAR predictions on first 4 showcase scenes for Fig. 16-style maps
            if idx < 4:
                pred_clear = predict(model, gt, sar)
                _write_png(pred_clear['rgb'][0], visuals_dir / f'clearpred_{stem}.png')
                sar_noisy = add_deterministic_noise(sar, 0.10, 42000 + idx)
                pred_noisy = predict(model, hazy, sar_noisy)
                _write_png(pred_noisy['rgb'][0], visuals_dir / f'noisepred_{stem}.png')
                sar_spk = add_gamma_speckle(sar, 1, 52000 + idx)
                pred_spk = predict(model, hazy, sar_spk)
                _write_png(pred_spk['rgb'][0], visuals_dir / f'speckle1pred_{stem}.png')
            saved.append(stem)
    return saved


def measure_gflops_512(model, sar_channels, device):
    """Measure exact single-image 512x512 GFLOPs using PyTorch FlopCounterMode."""
    try:
        import torch
        from torch.utils.flop_counter import FlopCounterMode
        hazy = torch.zeros(1, 3, 512, 512, device=device)
        sar = torch.zeros(1, sar_channels, 512, 512, device=device)
        with torch.inference_mode(), FlopCounterMode(display=False) as fc:
            model(hazy, sar)
        return round(fc.get_total_flops() / 1e9, 2)
    except Exception:
        return None


def pack_light_bundle(run_dir, results_dir, zip_path):
    """Bundle all JSON/CSV/YAML/metrics + 5 sample PNGs into a <2 MB archive (no .pt weights)."""
    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in ('config.yaml', 'environment.json', 'metrics.jsonl', 'session_stop.json'):
            p = Path(run_dir) / fname
            if p.is_file():
                zf.write(p, arcname=f'run/{fname}')
        for root_p in Path(results_dir).rglob('*'):
            if not root_p.is_file():
                continue
            rel = root_p.relative_to(results_dir)
            # Exclude full 2,000-image rgb/gray/haze PNG dumps if present; keep visuals/ + JSON/CSV
            if rel.parts[0] == 'test' and len(rel.parts) > 1 and rel.parts[1] in ('rgb', 'gray', 'haze'):
                continue
            if root_p.suffix.lower() in ('.json', '.csv', '.yaml', '.txt', '.png'):
                zf.write(root_p, arcname=f'results/{rel.as_posix()}')
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f'Packed lightweight results bundle: {zip_path} ({size_mb:.2f} MB)', flush=True)
    return zip_path


def log_final_to_wandb(config, run_dir, final_summary, stress_report, results_dir,
                       weights_path=None, upload_weights=False):
    from graytocolor.runtime import init_wandb, load_checkpoint

    resume_id = None
    last_pt = Path(run_dir) / 'last.pt'
    if last_pt.is_file():
        try:
            resume_id = load_checkpoint(last_pt).get('wandb_run_id')
        except Exception:
            pass
    wb_run = init_wandb(config, run_dir, resume_id=resume_id)
    if wb_run is None:
        return
    try:
        import wandb
        for k, v in final_summary.get('test_metrics', {}).items():
            wb_run.summary[f'test/{k}'] = v
        for k, v in final_summary.get('negative_alteration', {}).items():
            if isinstance(v, (int, float)):
                wb_run.summary[f'clean_maa/{k}'] = v
        for cname, deltas in stress_report.get('deltas_vs_clean_sar', {}).items():
            for dk, dv in deltas.items():
                wb_run.summary[f'stress/{cname}/{dk}'] = dv

        # Log lightweight results artifact (JSON/CSV/YAML)
        art = wandb.Artifact(
            name=f"results-{final_summary['experiment']}-s{final_summary['seed']}",
            type='evaluation',
        )
        for p in (
            Path(run_dir) / 'metrics.jsonl',
            Path(run_dir) / 'config.yaml',
            Path(run_dir) / 'environment.json',
            Path(results_dir) / 'final_experiment_summary.json',
            Path(results_dir) / 'stress' / 'stress_test.json',
            Path(results_dir) / 'test' / 'summary.json',
            Path(results_dir) / 'test' / 'per_image.csv',
        ):
            if p.is_file():
                art.add_file(str(p))
        wb_run.log_artifact(art)

        if upload_weights and weights_path and Path(weights_path).is_file():
            w_art = wandb.Artifact(
                name=f"weights-{final_summary['experiment']}-s{final_summary['seed']}",
                type='model',
            )
            w_art.add_file(str(weights_path))
            wb_run.log_artifact(w_art)
        wb_run.finish()
    except Exception as exc:
        print(f'[W&B] Final summary upload skipped ({exc})', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-url', default='https://github.com/sumire25/SARguidedRSID.git')
    parser.add_argument('--branch', default='thesis-framework')
    parser.add_argument('--config', required=True, help='e.g. configs/e4_sar_twostage_ycc.yaml')
    parser.add_argument('--seed', type=int, default=None, help='Override training seed')
    parser.add_argument('--epochs', type=int, default=None, help='Override total epochs')
    parser.add_argument('--resume', default=None, help='Path to last.pt for chained 150-ep sessions')
    parser.add_argument('--stop-after-epoch', type=int, default=None,
                        help='Stop cleanly after epoch N (e.g., 80 for Session 1 of 150-ep run)')
    parser.add_argument('--max-hours', type=float, default=10.5,
                        help='Per-session wall-clock safety guard (default 10.5 h < 12 h Kaggle limit)')
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--repo-dir', default='/kaggle/working/SARguidedRSID')
    parser.add_argument('--work-root', default='/kaggle/working')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--skip-train', action='store_true')
    parser.add_argument('--skip-eval', action='store_true',
                        help='Use on Session 1 of a 2-session chained 150-ep run')
    parser.add_argument('--stress-images', type=int, default=200)
    parser.add_argument('--no-wandb', action='store_true')
    parser.add_argument('--wandb-project', default='sar-guided-rsid')
    parser.add_argument('--wandb-entity', default=None)
    parser.add_argument('--upload-weights-wandb', action='store_true')
    parser.add_argument('--use-local-repo', action='store_true',
                        help='Skip git clone/fetch (for local dry runs)')
    args = parser.parse_args()

    start_time = time.time()
    print('=== Starting Unified Single-GPU Kaggle Experiment Worker ===', flush=True)
    data_root = Path(args.data_root) if args.data_root else find_mrshaze_root()
    print(f'Discovered MRSHaze root: {data_root}', flush=True)

    if args.use_local_repo:
        repo_dir = Path(args.repo_dir).resolve()
        git_hash = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo_dir).decode().strip()
    else:
        repo_dir, git_hash = setup_repository(args.repo_url, args.branch, args.repo_dir)

    config_path = repo_dir / args.config
    if not config_path.is_file():
        raise FileNotFoundError(f'Config not found: {config_path}')

    import yaml
    cfg = yaml.safe_load(config_path.read_text())
    seed = args.seed if args.seed is not None else cfg['seed']
    exp_name = cfg.get('experiment', Path(args.config).stem)
    run_tag = f'{exp_name}_s{seed}'
    work_root = Path(args.work_root)
    run_dir = work_root / 'runs' / run_tag
    results_dir = work_root / 'results' / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    cfg['seed'] = seed
    cfg['data']['root'] = str(data_root)
    if cfg['data'].get('split_manifest'):
        manifest_abs = repo_dir / cfg['data']['split_manifest']
        if manifest_abs.is_file():
            cfg['data']['split_manifest'] = str(manifest_abs)
    cfg['run_dir'] = str(run_dir)
    if args.epochs is not None:
        cfg['train']['joint_epochs'] = args.epochs
    cfg['train']['max_hours'] = args.max_hours
    cfg.setdefault('wandb', {})['enabled'] = not args.no_wandb
    cfg['wandb']['project'] = args.wandb_project
    if args.wandb_entity:
        cfg['wandb']['entity'] = args.wandb_entity
    cfg['wandb']['name'] = run_tag
    cfg['wandb']['group'] = exp_name

    effective_cfg = run_dir / 'effective_config.yaml'
    effective_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False))

    if not args.skip_train:
        train_cmd = [sys.executable, '-u', 'train.py', '--config', str(effective_cfg),
                     '--device', args.device]
        if args.resume:
            train_cmd.extend(['--resume', str(args.resume)])
        if args.stop_after_epoch is not None:
            train_cmd.extend(['--stop-after-epoch', str(args.stop_after_epoch)])
        subprocess.run(train_cmd, cwd=repo_dir, check=True)

    if args.skip_eval:
        print('Skipping test evaluation (--skip-eval set for intermediate chained session).', flush=True)
        return

    weights_path = run_dir / 'best.pt'
    if not weights_path.is_file():
        weights_path = run_dir / 'last.pt'
    if not weights_path.is_file():
        raise FileNotFoundError(f'No checkpoint found in {run_dir}')

    # 1. Exact full-frame float test evaluation (2,000 test pairs; includes LPIPS if available)
    test_out = results_dir / 'test'
    infer_cmd = [
        sys.executable, '-u', 'infer.py',
        '--weights', str(weights_path),
        '--data-root', str(data_root),
        '--split', 'test',
        '--output-dir', str(test_out),
        '--device', args.device,
        '--no-save-images',
        '--lpips',
    ]
    subprocess.run(infer_cmd, cwd=repo_dir, check=True)

    # 2. Paired 10-condition SAR stress test (incl. Gamma speckle) + Clear-sky MAA + 12 sample visuals
    sys.path.insert(0, str(repo_dir))
    from graytocolor.model import build_model
    from graytocolor.runtime import load_checkpoint, select_device
    from graytocolor.stress_test import run_stress_test

    ckpt = load_checkpoint(weights_path)
    dev = select_device(args.device)
    model = build_model(ckpt['config']['model']).to(dev).eval()
    model.load_state_dict(ckpt['model'])

    gflops_512 = measure_gflops_512(model, ckpt['config']['model'].get('sar_channels', 1), dev)
    stress_report, neg_report = run_stress_test(
        model, ckpt['config'], data_root, results_dir / 'stress', dev,
        max_images=args.stress_images, clear_images=min(100, args.stress_images), seed=42,
    )
    save_sample_visuals(model, ckpt['config'], data_root, results_dir / 'visuals', dev, count=12)

    # Also evaluate epoch_30.pt milestone automatically if present (for 150-ep runs!)
    milestone_30 = run_dir / 'epoch_30.pt'
    if milestone_30.is_file() and ckpt['epoch'] > 30:
        print('\n--- Evaluating Epoch-30 Milestone for Table A Apples-to-Apples Ablation ---', flush=True)
        subprocess.run([
            sys.executable, '-u', 'infer.py',
            '--weights', str(milestone_30),
            '--data-root', str(data_root),
            '--split', 'test',
            '--output-dir', str(results_dir / 'test_epoch30'),
            '--device', args.device,
            '--no-save-images',
            '--lpips',
        ], cwd=repo_dir, check=True)
        m30_ckpt = load_checkpoint(milestone_30)
        m30_model = build_model(m30_ckpt['config']['model']).to(dev).eval()
        m30_model.load_state_dict(m30_ckpt['model'])
        run_stress_test(
            m30_model, m30_ckpt['config'], data_root, results_dir / 'stress_epoch30', dev,
            max_images=args.stress_images, clear_images=min(100, args.stress_images), seed=42,
        )

    elapsed_hours = (time.time() - start_time) / 3600.0
    test_summary = json.loads((test_out / 'summary.json').read_text())
    final_summary = {
        'experiment': exp_name,
        'run_tag': run_tag,
        'seed': seed,
        'arch': ckpt['config']['model'].get('arch', 'sar_twostage_ycc'),
        'active_parameters': test_summary.get('active_parameters'),
        'gflops_512': gflops_512,
        'checkpoint_epoch': ckpt['epoch'],
        'branch': args.branch,
        'git_commit': git_hash,
        'config_file': str(args.config),
        'total_elapsed_hours': round(elapsed_hours, 3),
        'test_metrics': test_summary.get('mean', {}),
        'negative_alteration': neg_report,
        'stress_deltas_vs_clean_sar': stress_report.get('deltas_vs_clean_sar', {}),
    }
    (results_dir / 'final_experiment_summary.json').write_text(
        json.dumps(final_summary, indent=2, allow_nan=False) + '\n')
    print('\n=== FINAL EXPERIMENT SUMMARY ===', flush=True)
    print(json.dumps(final_summary, indent=2), flush=True)

    # 3. Pack <2 MB lightweight zip bundle
    zip_path = work_root / f'results_light_{run_tag}.zip'
    pack_light_bundle(run_dir, results_dir, zip_path)

    # 4. Log final summaries + lightweight artifact to W&B (graceful fallback)
    if not args.no_wandb:
        log_final_to_wandb(
            cfg, run_dir, final_summary, stress_report, results_dir,
            weights_path=weights_path, upload_weights=args.upload_weights_wandb,
        )


if __name__ == '__main__':
    main()
