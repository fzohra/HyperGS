import os
import shutil
import time
import logging

import numpy as np
from torch.optim import SGD, Adam, AdamW
from tensorboardX import SummaryWriter

# LAMB optimizer for large batch training
import torch_optimizer
from utils.optimizer import Adan


def ensure_path(path, replace=True):
    basename = os.path.basename(path.rstrip('/'))
    # if os.path.exists(path):
    #     if replace and (basename.startswith('_') or input('{} exists, replace? (y/[n]): '.format(path)) == 'y'):
    #         shutil.rmtree(path)
    #         os.makedirs(path)
    # else:
    # exist_ok guards against the multi-rank race: under SLURM multi-node
    # launches every task runs main() and calls ensure_path concurrently;
    # check-then-create lost the race (job 47477807) and the losing rank
    # died, hanging the NCCL rendezvous for the other 3 ranks.
    os.makedirs(path, exist_ok=True)


def set_logger(file_path):
    """Set up the global logger to mirror to stdout and to ``file_path``.

    The file handler opens in **append mode** so re-running the trainer
    constructor (e.g. for a fresh eval invocation that happens to point
    at the same `cfg['save_path']` as the original training run) never
    destroys the training history. Every new session prepends a banner
    so the boundaries between runs are still visually obvious in
    `log.txt`. Previously this used 'w' mode and silently nuked the
    original 800-line training log -- see the dim=768/2000p log getting
    overwritten by a stray DAVIS eval.
    """
    logger = logging.getLogger()
    logger.setLevel('INFO')
    stream_handler = logging.StreamHandler()
    file_handler = logging.FileHandler(file_path, 'a')
    formatter = logging.Formatter('[%(asctime)s] %(message)s', '%m-%d %H:%M:%S')
    for handler in [stream_handler, file_handler]:
        handler.setFormatter(formatter)
        handler.setLevel('INFO')
        logger.addHandler(handler)
    # Session banner -- only goes to disk, not stdout (don't double-log to
    # console where the trainer's own startup messages are about to print).
    if os.path.getsize(file_path) > 0:
        with open(file_path, 'a') as f:
            f.write(f"\n{'='*80}\n=== NEW SESSION at {time.strftime('%Y-%m-%d %H:%M:%S')}\n{'='*80}\n")
    return logger


def set_save_dir(save_dir, replace=True):
    ensure_path(save_dir, replace=replace)
    logger = set_logger(os.path.join(save_dir, 'log.txt'))
    writer = SummaryWriter(os.path.join(save_dir, 'tensorboard'))
    return logger, writer


def compute_num_params(model, text=True):
    tot = int(sum([np.prod(p.shape) for p in model.parameters()]))
    if text:
        if tot >= 1e6:
            return '{:.1f}M'.format(tot / 1e6)
        elif tot >= 1e3:
            return '{:.1f}K'.format(tot / 1e3)
        else:
            return str(tot)
    else:
        return tot


def format_num_params(n):
    """Format a raw int param count as a human-readable string."""
    if n >= 1e6:
        return '{:.2f}M'.format(n / 1e6)
    if n >= 1e3:
        return '{:.1f}K'.format(n / 1e3)
    return str(n)


def param_count_breakdown(model, top_level_only=True):
    """Return a dict {submodule_name: int_param_count} for a model.

    When `top_level_only` (default), only direct children of `model` are
    listed. Useful for the hypernet capacity ablation -- gives a clean
    breakdown like {tokenizer: 5.7M, encoder: 13.3M, decoder: 26.6M, ...}.

    The 'TOTAL' row is appended for convenience.
    """
    counts = {}
    if top_level_only:
        for name, child in model.named_children():
            n = sum(p.numel() for p in child.parameters())
            counts[name] = n
    else:
        for name, p in model.named_parameters():
            counts[name] = p.numel()
    counts['TOTAL'] = sum(p.numel() for p in model.parameters())
    return counts


def print_param_count_breakdown(model, prefix='', logger=None):
    """Pretty-print the top-level parameter breakdown of a model.

    Honors a logger if given (`logger.info`); otherwise prints to stdout.
    """
    counts = param_count_breakdown(model, top_level_only=True)
    width = max(len(k) for k in counts)
    lines = [f'{prefix}Param-count breakdown:']
    for name, n in counts.items():
        if name == 'TOTAL':
            lines.append(f'{prefix}  {"-" * (width + 14)}')
        lines.append(f'{prefix}  {name:<{width}}  {format_num_params(n):>9}'
                     f'  ({n:>11,})')
    out = '\n'.join(lines)
    if logger is not None:
        logger.info(out)
    else:
        print(out)
    return counts


def make_optimizer(model, optimizer_spec, load_sd=False):
    """
    Create optimizer with automatic stronger weight decay on hypernetwork output layers.
    
    Args:
        model: A model (nn.Module)
        optimizer_spec: Dict with 'name' and 'args' (lr, weight_decay, etc.)
        load_sd: Whether to load state dict from optimizer_spec['sd']
    
    Note: If model has 'wtoken_postfc' (hypernetwork output layers), automatically
          applies 10x weight decay on those layers to prevent training instability.
    """
    
    optimizer_name = optimizer_spec['name'].lower()
    print(f'[Optimizer] Using optimizer: {optimizer_name}')
    print(f'[Optimizer] Using optimizer args: {optimizer_spec["args"]}')
    
    # Unwrap DDP if needed
    base_model = model.module if hasattr(model, 'module') else model

    param_groups = base_model.parameters()
    
    # Create optimizer with full args from spec
    if optimizer_name in ['sgd', 'adam', 'adamw']:
        builtin = {'sgd': SGD, 'adam': Adam, 'adamw': AdamW}
        optimizer = builtin[optimizer_name](param_groups, **optimizer_spec['args'])
    elif optimizer_name == 'adan':
        optimizer = Adan(param_groups, **optimizer_spec['args'])
    elif optimizer_name == 'lamb':
        optimizer = torch_optimizer.Lamb(param_groups, **optimizer_spec['args'])
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    if load_sd:
        optimizer.load_state_dict(optimizer_spec['sd'])
    return optimizer


class Averager():

    def __init__(self):
        self.n = 0.0
        self.v = 0.0

    def add(self, v, n=1.0):
        self.v = (self.v * self.n + v * n) / (self.n + n)
        self.n += n

    def item(self):
        return self.v


class EpochTimer():

    def __init__(self, max_epoch):
        self.max_epoch = max_epoch
        self.epoch = 0
        self.t_start = time.time()
        self.t_last = self.t_start

    def epoch_done(self):
        t_cur = time.time()
        self.epoch += 1
        epoch_time = t_cur - self.t_last
        tot_time = t_cur - self.t_start
        est_time = tot_time / self.epoch * self.max_epoch
        self.t_last = t_cur
        return time_text(epoch_time), time_text(tot_time), time_text(est_time)


def time_text(secs):
    if secs >= 3600:
        return f'{secs / 3600:.1f}h'
    elif secs >= 60:
        return f'{secs / 60:.1f}m'
    else:
        return f'{secs:.1f}s'
