"""Train controlled SAR-optical dehazing architectures on MRSHaze (single-GPU)."""
import argparse
import copy
import itertools
import json
import math
import platform
import shutil
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import yaml

from graytocolor.color import rgb_to_ycbcr
from graytocolor.data import (
    MRSHazeDataset,
    dataset_options,
    load_manifest,
    make_split,
    paired_records,
    write_manifest,
)
from graytocolor.losses import RestorationLoss, dws_kl_scale
from graytocolor.metrics import image_metrics, psnr, ssim
from graytocolor.model import build_model
from graytocolor.runtime import (
    active_parameters,
    append_json,
    assert_resume_compatible,
    init_wandb,
    load_checkpoint,
    load_config,
    restore_rng,
    rng_state,
    save_checkpoint,
    seed_everything,
    seed_worker,
    select_device,
    validate_config,
)


def phase_plan(config):
    t = config['train']
    lengths = [(name, t[f'{name}_epochs']) for name in ('gray', 'color', 'joint')]
    if config['mode'] == 'e2e':
        lengths = [('joint', sum(n for _, n in lengths))]
    plan = []
    for name, count in lengths:
        plan.extend((name, epoch, count) for epoch in range(count))
    return plan


def learning_rate(t, phase_epoch, phase_epochs, progress):
    position = phase_epoch + progress
    warmup = min(t['warmup_epochs'], max(0, phase_epochs - 1))
    if warmup and position < warmup:
        return t['min_lr'] + (t['lr'] - t['min_lr']) * (position + 1e-3) / warmup
    fraction = min(1, max(0, (position - warmup) / max(1, phase_epochs - warmup)))
    return t['min_lr'] + 0.5 * (t['lr'] - t['min_lr']) * (1 + math.cos(math.pi * fraction))


@torch.inference_mode()
def validate(model, loader, device, phase, deadline=None, criterion=None, kl_scale=1.0):
    model.eval()
    totals, count = {}, 0
    for batch in loader:
        if deadline is not None and time.monotonic() >= deadline:
            return None  # Partial validation must not select a best model.
        hazy, sar, gt = [batch[k].to(device) for k in ('hazy', 'sar', 'gt')]
        output = model(hazy, sar, structure_only=phase == 'gray')
        if phase == 'gray':
            gray_gt = rgb_to_ycbcr(gt)[:, :1]
            metrics = {'gray_psnr': psnr(output['gray'], gray_gt),
                       'gray_ssim': ssim(output['gray'], gray_gt)}
        else:
            metrics = image_metrics(output['rgb'], gt, output['gray'], output.get('gamut_scale'))
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value.sum().item()
        if criterion is not None:
            vloss, vterms = criterion(output, hazy, gt, phase, kl_scale=kl_scale)
            bs = gt.shape[0]
            totals['total'] = totals.get('total', 0.0) + vloss.item() * bs
            for k, v in vterms.items():
                totals[f'loss_{k}'] = totals.get(f'loss_{k}', 0.0) + v * bs
        count += gt.shape[0]
    if deadline is not None and time.monotonic() >= deadline:
        return None
    return {key: value / count for key, value in totals.items()}


def _resolve_split_manifest(config, checkpoint):
    if checkpoint:
        return checkpoint['split']
    manifest_path = config['data'].get('split_manifest')
    if manifest_path:
        p = Path(manifest_path)
        if p.is_file():
            return load_manifest(p)
    return None


def train(config, resume=None, init_weights=None, stop_after_epoch=None):
    """Single-GPU training with milestone checkpoints, optional early stopping, and W&B."""
    validate_config(config)
    session_started = time.monotonic()
    hours = config['train'].get('max_hours')
    deadline = session_started + hours * 3600 if hours is not None else None
    if resume and init_weights:
        raise ValueError('Use either --resume or --init-weights')
    seed_everything(config['seed'])
    device = select_device(config['device'])
    run_dir = Path(config['run_dir'])
    run_dir.mkdir(parents=True, exist_ok=True)
    if not resume and (run_dir / 'last.pt').exists():
        raise FileExistsError(f'{run_dir}/last.pt exists; use --resume or a new run directory')
    checkpoint = load_checkpoint(resume) if resume else None
    if checkpoint:
        assert_resume_compatible(config, checkpoint['config'])

    records = paired_records(config['data']['root'], 'train')
    # Separate split_seed (fixed across multi-seed runs) from training seed.
    split_seed = config['data'].get('split_seed', 42)
    fixed_manifest = _resolve_split_manifest(config, checkpoint)
    train_records, val_records, manifest = make_split(
        records, config['data']['val_fraction'], split_seed, manifest=fixed_manifest)
    write_manifest(run_dir / 'split.json', manifest)
    (run_dir / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))

    t = config['train']
    clean_prob = float(config['data'].get('clean_sample_prob', 0.0))
    train_ds = MRSHazeDataset(
        train_records, crop_size=config['data']['crop_size'],
        augment=True, clean_prob=clean_prob, **dataset_options(config),
    )
    if t['max_val_images']:
        val_records = val_records[:t['max_val_images']]
    val_ds = MRSHazeDataset(val_records, **dataset_options(config))

    generator = torch.Generator().manual_seed(config['seed'])
    loader = DataLoader(
        train_ds, batch_size=t['batch_size'], shuffle=True,
        num_workers=t['num_workers'], pin_memory=device.type == 'cuda',
        worker_init_fn=seed_worker, generator=generator, drop_last=False,
        persistent_workers=t['num_workers'] > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, num_workers=0,
        generator=torch.Generator().manual_seed(split_seed),
    )

    model = build_model(config['model']).to(device)
    optimizer = torch.optim.AdamW(
        model.parameter_groups(), lr=t['lr'], weight_decay=t['weight_decay'])
    criterion = RestorationLoss(config['loss'], config['model'].get('use_sar', True))
    amp = t['amp'] and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)

    start_epoch, best, no_improve_evals = 0, {}, 0
    wandb_run_id = None
    if checkpoint:
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        if checkpoint['scaler']:
            scaler.load_state_dict(checkpoint['scaler'])
        start_epoch = checkpoint['epoch']
        best = checkpoint['best']
        no_improve_evals = checkpoint.get('no_improve_evals', 0)
        wandb_run_id = checkpoint.get('wandb_run_id')
        restore_rng(checkpoint['rng'], generator)
    elif init_weights:
        initial = load_checkpoint(init_weights)
        model.load_state_dict(initial['model'])

    plan = phase_plan(config)
    if start_epoch >= len(plan):
        print(f'All {len(plan)} epochs already completed.', flush=True)
        return
    if stop_after_epoch is not None and stop_after_epoch <= start_epoch:
        raise ValueError('--stop-after-epoch must exceed completed epoch count')

    if checkpoint:
        source = Path(resume).parent
        carry_names = ['best.pt', 'best_gray.pt', 'best_color.pt', 'best_joint.pt']
        carry_names.extend(p.name for p in sorted(source.glob('epoch_*.pt')))
        for name in carry_names:
            old_path, new_path = source / name, run_dir / name
            if old_path.is_file() and not new_path.exists():
                old_best = load_checkpoint(old_path)
                assert_resume_compatible(config, old_best['config'])
                if old_best['epoch'] <= start_epoch and old_best['split'] == manifest:
                    shutil.copy2(old_path, new_path)
        history = source / 'metrics.jsonl'
        destination = run_dir / 'metrics.jsonl'
        if history.is_file() and not destination.exists():
            for line in history.read_text().splitlines():
                record = json.loads(line)
                if record['epoch'] <= start_epoch:
                    append_json(destination, record)

    gpu_name = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'
    metadata = {
        'experiment': config.get('experiment', run_dir.name),
        'arch': config['model'].get('arch', 'sar_twostage_ycc'),
        'seed': config['seed'],
        'split_seed': split_seed,
        'torch': str(torch.__version__),
        'python': platform.python_version(),
        'device': str(device),
        'gpu_name': gpu_name,
        'parameters': active_parameters(model),
        'train_images': len(train_ds),
        'val_images': len(val_ds),
        'total_epochs': len(plan),
    }
    (run_dir / 'environment.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata), flush=True)

    wb_run = init_wandb(config, run_dir, resume_id=wandb_run_id)
    if wb_run is not None:
        wandb_run_id = wb_run.id
        wb_run.config.update({'active_parameters': metadata['parameters'], 'gpu_name': gpu_name},
                             allow_val_change=True)

    batches = min(len(loader), t['max_train_batches'] or len(loader))
    completed_epoch = start_epoch
    last_epoch_seconds = checkpoint.get('metrics', {}).get('seconds') if checkpoint else None
    milestones = set(t.get('save_milestones') or [])
    patience = t.get('early_stopping_patience')
    min_delta = float(t.get('early_stopping_min_delta', 0.01))
    kl_warmup = int(t.get('kl_warmup_epochs', 2))

    def checkpoint_state(epoch, phase, metrics):
        return {
            'format_version': 1,
            'config': copy.deepcopy(config),
            'epoch': epoch,
            'phase': phase,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scaler': scaler.state_dict(),
            'best': best,
            'no_improve_evals': no_improve_evals,
            'wandb_run_id': wandb_run_id,
            'split': manifest,
            'rng': rng_state(generator),
            'metrics': metrics,
        }

    save_checkpoint(run_dir / 'last.pt', checkpoint_state(
        start_epoch, checkpoint['phase'] if checkpoint else plan[0][0],
        checkpoint.get('metrics', {}) if checkpoint else {}))

    def finish_wandb():
        if wb_run is not None:
            try:
                wb_run.finish()
            except Exception:
                pass

    def stop_for_time(reason):
        status = {'reason': reason, 'completed_epoch': completed_epoch,
                  'elapsed_hours': (time.monotonic() - session_started) / 3600,
                  'resume_checkpoint': str(run_dir / 'last.pt')}
        (run_dir / 'session_stop.json').write_text(json.dumps(status, indent=2) + '\n')
        print(f'Time budget stop: {reason}. Preserved epoch {completed_epoch} in '
              f'{run_dir}/last.pt; resume it in another Kaggle session.', flush=True)
        finish_wandb()

    for epoch in range(start_epoch, len(plan)):
        if deadline is not None:
            remaining = deadline - time.monotonic()
            estimate = 1.25 * last_epoch_seconds + 60 if last_epoch_seconds else 0
            if remaining <= 0 or (estimate and remaining < estimate):
                stop_for_time('insufficient time for another complete epoch')
                return
        phase, phase_epoch, phase_epochs = plan[epoch]
        model.set_phase(phase)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        totals = {}
        seen, updates = 0, 0
        grad_norm_sum = 0.0
        started = time.monotonic()
        teacher_ratio = (t['teacher_start'] * (1 - phase_epoch / (phase_epochs - 1))
                         if phase == 'color' and phase_epochs > 1 else 0.0)
        kl_scale = dws_kl_scale(epoch, len(plan), warmup_epochs=kl_warmup)
        use_sar = bool(config['model'].get('use_sar', True))

        for batch_index, batch in enumerate(itertools.islice(loader, batches)):
            if deadline is not None and time.monotonic() >= deadline:
                stop_for_time('budget reached during training; incomplete epoch discarded')
                return
            hazy, sar, gt = [batch[k].to(device, non_blocking=True) for k in ('hazy', 'sar', 'gt')]
            is_clean = batch['is_clean'].to(device, non_blocking=True) if 'is_clean' in batch else None
            available = torch.ones(hazy.shape[0], 1, 1, 1, device=device)
            if use_sar and t['sar_dropout']:
                available = (torch.rand_like(available) >= t['sar_dropout']).to(sar.dtype)
                sar = sar * available
            lr = learning_rate(t, phase_epoch, phase_epochs, batch_index / batches)
            for group in optimizer.param_groups:
                group['lr'] = lr * (t['gray_joint_lr_scale']
                                    if phase == 'joint' and group['name'] == 'structure' else 1.0)
            detach = phase == 'color' or config['mode'] == 'modular'
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                output = model(
                    hazy, sar, detach_structure=detach,
                    teacher_gray=rgb_to_ycbcr(gt)[:, :1] if teacher_ratio else None,
                    teacher_ratio=teacher_ratio, structure_only=phase == 'gray',
                )
                loss, terms = criterion(
                    output, hazy, gt, phase, sar_available=available,
                    is_clean=is_clean, kl_scale=kl_scale,
                )
            if not torch.isfinite(loss):
                finish_wandb()
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch+1}, batch {batch_index+1}')
            group_start = (batch_index // t['accumulation_steps']) * t['accumulation_steps']
            group_size = min(t['accumulation_steps'], batches - group_start)
            scaler.scale(loss / group_size).backward()
            if (batch_index + 1) % t['accumulation_steps'] == 0 or batch_index + 1 == batches:
                scaler.unscale_(optimizer)
                gn = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), t['grad_clip'], error_if_nonfinite=not amp)
                if torch.isfinite(gn):
                    grad_norm_sum += float(gn.item())
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
            bs = hazy.shape[0]
            seen += bs
            for key, value in {'total': loss.item(), **terms}.items():
                totals[key] = totals.get(key, 0.0) + value * bs
            if batch_index == 0 or (batch_index + 1) % 150 == 0 or batch_index + 1 == batches:
                print(f'Epoch {epoch+1}/{len(plan)} [{phase}] batch {batch_index+1}/{batches}'
                      f' loss={loss.item():.5f} lr={lr:.2e} kl_scale={kl_scale:.3f}', flush=True)

        boundary = epoch + 1 == len(plan) or plan[epoch + 1][0] != phase
        is_milestone = (epoch + 1) in milestones
        do_validation = (epoch + 1) % t['val_every'] == 0 or boundary or is_milestone
        if deadline is not None and time.monotonic() >= deadline:
            stop_for_time('budget reached before validation; incomplete epoch discarded')
            return
        validation = (validate(model, val_loader, device, phase, deadline,
                               criterion=criterion, kl_scale=kl_scale)
                      if do_validation else {})
        if validation is None:
            stop_for_time('budget reached during validation; incomplete epoch discarded')
            return

        metric_name = 'gray_psnr' if phase == 'gray' else 'psnr'
        improved = bool(validation) and validation[metric_name] > best.get(phase, -float('inf')) + (min_delta if patience else 0.0)
        strict_best = bool(validation) and validation[metric_name] > best.get(phase, -float('inf'))
        if strict_best:
            best[phase] = validation[metric_name]
        if do_validation:
            no_improve_evals = 0 if improved else no_improve_evals + 1

        record = {
            'epoch': epoch + 1,
            'phase': phase,
            'phase_epoch': phase_epoch + 1,
            'teacher_ratio': teacher_ratio,
            'kl_scale': kl_scale,
            'lr': lr,
            'grad_norm': grad_norm_sum / max(1, updates),
            'optimizer_updates': updates,
            'seconds': time.monotonic() - started,
            'train': {k: v / seen for k, v in totals.items()},
            'val': validation,
        }
        append_json(run_dir / 'metrics.jsonl', record)
        print(json.dumps(record), flush=True)

        if wb_run is not None:
            wb_log = {
                'epoch': epoch + 1,
                'lr': lr,
                'grad_norm': record['grad_norm'],
                'kl_scale': kl_scale,
                'epoch_seconds': record['seconds'],
                **{f'train/{k}': v for k, v in record['train'].items()},
                **{f'val/{k}': v for k, v in validation.items()},
            }
            wb_run.log(wb_log, step=epoch + 1)

        state = checkpoint_state(epoch + 1, phase, record)
        save_checkpoint(run_dir / 'last.pt', state)
        if strict_best:
            save_checkpoint(run_dir / f'best_{phase}.pt', state)
            if phase == plan[-1][0]:
                save_checkpoint(run_dir / 'best.pt', state)
        if is_milestone:
            save_checkpoint(run_dir / f'epoch_{epoch+1}.pt', state)
            print(f'Saved milestone checkpoint {run_dir}/epoch_{epoch+1}.pt', flush=True)

        completed_epoch = epoch + 1
        last_epoch_seconds = time.monotonic() - started
        print(f'Saved {run_dir}/last.pt (completed epoch {completed_epoch}).', flush=True)

        if patience is not None and no_improve_evals >= patience:
            print(f'Early stopping triggered at epoch {epoch+1} '
                  f'({no_improve_evals} validation checks without >={min_delta} improvement).', flush=True)
            break
        if stop_after_epoch is not None and epoch + 1 >= stop_after_epoch:
            print(f'Stopped after completed epoch {epoch+1}; resume from {run_dir}/last.pt', flush=True)
            break

    finish_wandb()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='mrshaze.yaml')
    parser.add_argument('--data-root')
    parser.add_argument('--run-dir')
    parser.add_argument('--device')
    parser.add_argument('--mode', choices=['hybrid', 'e2e', 'modular'])
    parser.add_argument('--seed', type=int, help='Override training RNG seed (split_seed remains fixed)')
    parser.add_argument('--epochs', type=int, help='Override joint_epochs for E2E runs')
    parser.add_argument('--split-manifest', help='Optional fixed split JSON path')
    parser.add_argument('--resume', help='Resume full state and unchanged schedule')
    parser.add_argument('--init-weights', help='Start a new schedule from model weights only')
    parser.add_argument('--stop-after-epoch', type=int,
                        help='Absolute epoch count; preserves schedule for another Kaggle session')
    parser.add_argument('--max-hours', type=float, help='Per-session training/validation time budget')
    parser.add_argument('--no-wandb', action='store_true', help='Disable Weights & Biases logging')
    parser.add_argument('--wandb-project', help='Override W&B project name')
    parser.add_argument('--wandb-entity', help='Override W&B entity (personal username or team)')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    config = load_config(args.config)
    for key in ('run_dir', 'device', 'mode'):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.data_root:
        config['data']['root'] = args.data_root
    if args.split_manifest:
        config['data']['split_manifest'] = args.split_manifest
    if args.seed is not None:
        config['seed'] = args.seed
    if args.epochs is not None:
        config['train']['joint_epochs'] = args.epochs
    if args.max_hours is not None:
        config['train']['max_hours'] = args.max_hours
    if args.no_wandb:
        config.setdefault('wandb', {})['enabled'] = False
    if args.wandb_project:
        config.setdefault('wandb', {})['project'] = args.wandb_project
        config['wandb']['enabled'] = True
    if args.wandb_entity:
        config.setdefault('wandb', {})['entity'] = args.wandb_entity
    train(config, args.resume, args.init_weights, args.stop_after_epoch)
