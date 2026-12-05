"""Configuration, reproducibility, portable checkpoints, and graceful W&B logging."""
import copy
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path):
    with open(path) as stream:
        config = yaml.safe_load(stream)
    return config


def validate_config(c):
    if c['mode'] not in ('hybrid', 'e2e', 'modular'):
        raise ValueError('mode must be hybrid, e2e or modular')
    t, d, m = c['train'], c['data'], c['model']
    if m['sar_channels'] != d['sar_channels']:
        raise ValueError('model.sar_channels and data.sar_channels must match')
    for key in ('gray_epochs', 'color_epochs', 'joint_epochs', 'num_workers'):
        if not isinstance(t[key], int) or t[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer')
    for key in ('batch_size', 'accumulation_steps', 'val_every'):
        if not isinstance(t[key], int) or t[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('max_train_batches', 'max_val_images'):
        if t[key] is not None and (not isinstance(t[key], int) or t[key] < 1):
            raise ValueError(f'{key} must be a positive integer or null')
    hours = t.get('max_hours')
    if hours is not None and (not isinstance(hours, (int, float)) or isinstance(hours, bool)
                              or not math.isfinite(hours) or hours <= 0):
        raise ValueError('max_hours must be finite and positive or null')
    if sum(t[k] for k in ('gray_epochs', 'color_epochs', 'joint_epochs')) < 1:
        raise ValueError('At least one training epoch is required')
    if not 0 <= t['sar_dropout'] < 1 or not 0 <= t['teacher_start'] <= 1:
        raise ValueError('Require sar_dropout in [0,1) and teacher_start in [0,1]')
    if not 0 < t['min_lr'] <= t['lr'] or t['gray_joint_lr_scale'] <= 0:
        raise ValueError('Require 0 < min_lr <= lr and gray_joint_lr_scale > 0')
    if t['warmup_epochs'] < 0 or t['grad_clip'] <= 0 or t['weight_decay'] < 0:
        raise ValueError('Invalid optimizer settings')
    patience = t.get('early_stopping_patience')
    if patience is not None and (not isinstance(patience, int) or patience < 1):
        raise ValueError('early_stopping_patience must be a positive integer or null')
    if c['loss']['gate_difference_scale'] <= 0:
        raise ValueError('gate_difference_scale must be > 0')
    for k, v in c['loss'].items():
        if isinstance(v, bool):
            continue
        if not math.isfinite(float(v)) or float(v) < 0:
            raise ValueError(f'Loss weight {k} must be finite and nonnegative')
    return c


def select_device(name):
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Supported devices: auto, cpu, cuda, cuda:N')
    return device


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def rng_state(generator):
    np_state = np.random.get_state()
    return {'python': random.getstate(),
            'numpy': [np_state[0], np_state[1].tolist(), *np_state[2:]],
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'loader': generator.get_state()}


def restore_rng(state, generator):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), *n[2:]))
    torch.set_rng_state(state['torch'].cpu())
    if torch.cuda.is_available() and len(state['cuda']) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])
    generator.set_state(state['loader'].cpu())


def save_checkpoint(path, checkpoint):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    torch.save(checkpoint, temp)
    os.replace(temp, path)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get('format_version') != 1:
        raise ValueError('Expected a SARGrayColor full-state checkpoint (format_version=1)')
    return checkpoint


def assert_resume_compatible(current, saved):
    def comparable(config):
        result = copy.deepcopy(config)
        for key in ('run_dir', 'device', 'wandb'):
            result.pop(key, None)
        result['data'].pop('root', None)
        result['data'].pop('split_manifest', None)
        result['train'].pop('num_workers', None)
        result['train'].pop('max_hours', None)
        return result
    if comparable(current) != comparable(saved):
        raise ValueError('Resume settings differ from checkpoint. Use its config, or '
                         '--init-weights for a new experiment/schedule.')


def append_json(path, record):
    with open(path, 'a') as stream:
        stream.write(json.dumps(record, allow_nan=False) + '\n')


def active_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def resolve_wandb_api_key():
    key = os.environ.get('WANDB_API_KEY')
    if key:
        return key.strip()
    try:
        from kaggle_secrets import UserSecretsClient
        secret = UserSecretsClient().get_secret('WANDB_API_KEY')
        if secret:
            return secret.strip()
    except Exception:
        pass
    return None


def init_wandb(config, run_dir, resume_id=None):
    """Initialize Weights & Biases with graceful offline/disabled fallback."""
    wb_cfg = config.get('wandb', {})
    if not wb_cfg.get('enabled', False):
        return None
    try:
        import wandb
    except ImportError:
        print('[W&B] wandb package not installed; continuing with local JSONL logging.', flush=True)
        return None

    api_key = resolve_wandb_api_key()
    if not api_key:
        print('[W&B] WANDB_API_KEY not found in env or Kaggle Secrets; continuing offline.', flush=True)
        return None

    os.environ['WANDB_API_KEY'] = api_key
    exp_name = wb_cfg.get('name') or f"{config.get('experiment', Path(run_dir).name)}_s{config['seed']}"
    entity = wb_cfg.get('entity') or None
    init_kwargs = {
        'project': wb_cfg.get('project', 'sar-guided-rsid'),
        'entity': entity,
        'name': exp_name,
        'group': wb_cfg.get('group') or config.get('experiment'),
        'tags': wb_cfg.get('tags') or [config['model'].get('arch', 'sar_twostage_ycc')],
        'config': config,
        'dir': str(run_dir),
    }
    if resume_id:
        init_kwargs['id'] = resume_id
        init_kwargs['resume'] = 'allow'

    try:
        wandb.login(key=api_key)
        run = wandb.init(**init_kwargs)
        print(f'[W&B] Active run: {run.name} (entity={run.entity}, id={run.id})', flush=True)
        return run
    except Exception as exc:
        # Academic/Org accounts sometimes default to an org entity that requires an
        # org-scoped API key; retry automatically against the personal username entity.
        if entity is None and 'organization API key' in str(exc):
            try:
                username = getattr(wandb.Api(api_key=api_key).viewer, 'username', None)
                if username:
                    print(f'[W&B] Org entity rejected personal key; retrying under personal entity "{username}"...', flush=True)
                    init_kwargs['entity'] = username
                    run = wandb.init(**init_kwargs)
                    print(f'[W&B] Active run: {run.name} (entity={run.entity}, id={run.id})', flush=True)
                    return run
            except Exception as exc2:
                exc = exc2
        print(f'[W&B] Failed to initialize ({exc}); continuing with local JSONL logging.', flush=True)
        return None
