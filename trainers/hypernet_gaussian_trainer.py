import torch
import torch.nn.functional as F
import torchvision
import einops
import wandb
import random
import math
import time
from pytorch_msssim import ssim

from .base_trainer import BaseTrainer
from trainers import register
from utils.quantization import HypernetworkQuantizer
from utils.progressive_precision import ProgressivePrecisionQuantizer, _BITS
import utils
from tqdm import tqdm
import torch.distributed as dist

@register('hypernet_gaussian_trainer')
class HypernetGaussianTrainer(BaseTrainer):

    def __init__(self, rank, cfg):
        super().__init__(rank, cfg)
        self.batch_idx = 0
        
        # Covariance regularization config
        self.cov_reg_cfg = cfg.get('covariance_regularization', {})
        
        # Mixed precision training (2-3x speedup for attention!)
        amp_cfg = cfg.get('amp', {})
        self.use_amp = amp_cfg.get('enabled', False)  # Enable by default
        self.amp_dtype = torch.bfloat16 if amp_cfg.get('dtype', 'bfloat16') == 'bfloat16' else torch.float16
        self.scaler = torch.amp.GradScaler('cuda', enabled=(self.amp_dtype == torch.float16))
        
        # Training time tracking
        self.total_train_time = 0.0
        
        # Progressive precision quantization (fake-quant during training)
        ppq_cfg = cfg.get('progressive_precision', {})
        self.ppq = ProgressivePrecisionQuantizer(ppq_cfg)
        
        # Adaptive regularization: track distribution percentiles with EMA
        # to find the least restrictive constraints that prevent divergence.
        # Only the most extreme outliers get penalized; the bulk is unrestricted.
        self.adaptive_reg = self.cov_reg_cfg.get('adaptive', False)
        if self.adaptive_reg:
            self.adaptive_min_erank = float(self.cov_reg_cfg.get('min_erank', 1.3))
            self.adaptive_max_scale = float(self.cov_reg_cfg.get('max_scale', 20.0))
            self.ema_momentum = self.cov_reg_cfg.get('ema_momentum', 0.99)
            self.erank_floor = self.cov_reg_cfg.get('erank_floor', 1.005)
            self.scale_ceiling = self.cov_reg_cfg.get('scale_ceiling', 200.0)
            self.erank_percentile = self.cov_reg_cfg.get('erank_percentile', 0.01)
            self.scale_percentile = self.cov_reg_cfg.get('scale_percentile', 0.99)
        
        if self.is_master:
            print(f"[AMP] Mixed precision: {self.use_amp}, dtype: {self.amp_dtype}")
            if self.adaptive_reg:
                print(f"[Adaptive Reg] Distribution-tracking enabled: "
                      f"init min_erank={self.adaptive_min_erank:.3f}, "
                      f"init max_scale={self.adaptive_max_scale:.1f}, "
                      f"ema={self.ema_momentum}, "
                      f"erank_pct={self.erank_percentile}, "
                      f"scale_pct={self.scale_percentile}, "
                      f"floor={self.erank_floor}, ceiling={self.scale_ceiling}")
            if self.ppq.enabled:
                print(f"[PPQ] Progressive precision enabled — "
                      f"target={ppq_cfg.get('target_precision', 'fp4')}, "
                      f"fp16@{ppq_cfg.get('fp16_start', 0.0):.0%}, "
                      f"fp8@{ppq_cfg.get('fp8_start', 0.25):.0%}, "
                      f"fp4@{ppq_cfg.get('fp4_start', 0.5):.0%}")
    
    def _get_reg_targets(self):
        """Return (min_erank, max_scale) — adaptive EMA values or config scalars."""
        if self.adaptive_reg:
            return self.adaptive_min_erank, self.adaptive_max_scale
        return (self.cov_reg_cfg.get('min_erank', 1.3),
                self.cov_reg_cfg.get('max_scale', 20.0))

    def _update_adaptive_targets(self, erank, scaling):
        """Track distribution extremes via EMA to find minimum necessary regularization.
        
        Uses configurable percentiles (erank_percentile, scale_percentile) to
        control how deep into the tail we track.  More extreme percentiles
        (e.g. 0.001 / 0.999) give more freedom; the defaults (0.01 / 0.99)
        preserve backward compatibility.
        """
        if not self.adaptive_reg:
            return
        with torch.no_grad():
            erank_low = torch.quantile(
                erank.detach().flatten(), self.erank_percentile).item()
            scale_high = torch.quantile(
                scaling.detach().flatten(), self.scale_percentile).item()

            m = self.ema_momentum
            self.adaptive_min_erank = max(
                self.erank_floor,
                m * self.adaptive_min_erank + (1 - m) * erank_low)
            self.adaptive_max_scale = min(
                self.scale_ceiling,
                m * self.adaptive_max_scale + (1 - m) * scale_high)

    def compute_covariance_regularization_scaling(self, scaling, update_adaptive=False):
        """
        Computes regularization using only scaling. 
        Rotation is mathematically irrelevant for 'needle-ness'.
        
        Returns both stats dict and regularization loss.
        
        Two types of regularization:
        1. Effective rank (erank): penalizes needle-like Gaussians (one axis >> other)
        2. Scale magnitude: penalizes large scaling values to prevent drift
        """
        reg_dict = {}
        eps = 1e-7

        eigenvalues = scaling.pow(2)  # [B, N, 2]
        lambda1, _ = eigenvalues.max(dim=-1)
        lambda2, _ = eigenvalues.min(dim=-1)

        total = lambda1 + lambda2 + eps
        q1 = lambda1 / total
        q2 = lambda2 / total

        entropy = -(q1 * torch.log(q1.clamp(min=eps)) + q2 * torch.log(q2.clamp(min=eps)))
        erank = torch.exp(entropy)

        if update_adaptive:
            self._update_adaptive_targets(erank, scaling.abs())

        reg_dict['erank_mean'] = erank.mean().item()
        reg_dict['erank_min'] = erank.min().item()
        
        reg_loss = 0.0
        
        if self.cov_reg_cfg.get('enabled', False):
            min_erank, max_scale = self._get_reg_targets()

            erank_weight = self.cov_reg_cfg.get('erank_weight', 0.1)
            
            if erank_weight > 0:
                erank_loss = torch.relu(min_erank - erank).mean()
                reg_loss = reg_loss + erank_weight * erank_loss
                reg_dict['erank_loss'] = erank_loss.item()
            
            scale_weight = self.cov_reg_cfg.get('scale_weight', 0.0)
            
            if scale_weight > 0:
                if self.cov_reg_cfg.get('decay_scale_weight', False):
                    base_lr = self.cfg['optimizer']['args']['lr']
                    current_lr = self.optimizer.param_groups[0]['lr']
                    scale_weight = scale_weight * (current_lr / base_lr)

                scale_excess = torch.relu(scaling - max_scale)
                scale_loss = scale_excess.pow(2).mean()
                reg_loss = reg_loss + scale_weight * scale_loss
                reg_dict['scale_loss'] = scale_loss.item()
                reg_dict['effective_scale_weight'] = scale_weight

            if self.adaptive_reg:
                reg_dict['adaptive_min_erank'] = self.adaptive_min_erank
                reg_dict['adaptive_max_scale'] = self.adaptive_max_scale

        return reg_loss, reg_dict

    def compute_covariance_regularization_3d(self, scaling_spatial, scaling_temporal,
                                              update_adaptive=False):
        """
        3D effective rank regularization for spatio-temporal Gaussians.

        Eigenvalues are (sx^2, sy^2, st^2). Erank ranges from 1 (needle) to
        3 (sphere). We penalise degenerate shapes in any dimension, including
        temporal needles (Gaussian that only exists at a single instant).
        """
        reg_dict = {}
        eps = 1e-7

        eigenvalues = torch.cat([
            scaling_spatial.pow(2),         # (B, N, 2)
            scaling_temporal.pow(2),        # (B, N, 1)
        ], dim=-1)                          # (B, N, 3)

        total = eigenvalues.sum(dim=-1, keepdim=True) + eps      # (B, N, 1)
        probs = eigenvalues / total                               # (B, N, 3)
        entropy = -(probs * torch.log(probs.clamp(min=eps))).sum(dim=-1)  # (B, N)
        erank = torch.exp(entropy)   # in [1, 3]

        all_scales = torch.cat([scaling_spatial, scaling_temporal], dim=-1)
        if update_adaptive:
            self._update_adaptive_targets(erank, all_scales.abs())

        reg_dict['erank_mean'] = erank.mean().item()
        reg_dict['erank_min'] = erank.min().item()

        reg_loss = 0.0

        if self.cov_reg_cfg.get('enabled', False):
            min_erank, max_scale = self._get_reg_targets()

            erank_weight = self.cov_reg_cfg.get('erank_weight', 0.1)
            if erank_weight > 0:
                erank_loss = torch.relu(min_erank - erank).mean()
                reg_loss = reg_loss + erank_weight * erank_loss
                reg_dict['erank_loss'] = erank_loss.item()

            scale_weight = self.cov_reg_cfg.get('scale_weight', 0.0)
            if scale_weight > 0:
                if self.cov_reg_cfg.get('decay_scale_weight', False):
                    base_lr = self.cfg['optimizer']['args']['lr']
                    current_lr = self.optimizer.param_groups[0]['lr']
                    scale_weight = scale_weight * (current_lr / base_lr)

                scale_excess = torch.relu(all_scales - max_scale)
                scale_loss = scale_excess.pow(2).mean()
                reg_loss = reg_loss + scale_weight * scale_loss
                reg_dict['scale_loss'] = scale_loss.item()
                reg_dict['effective_scale_weight'] = scale_weight

            if self.adaptive_reg:
                reg_dict['adaptive_min_erank'] = self.adaptive_min_erank
                reg_dict['adaptive_max_scale'] = self.adaptive_max_scale

        return reg_loss, reg_dict

    def compute_covariance_regularization(self, cholesky, update_adaptive=False):
        """
        Compute EFFECTIVE RANK regularization to prevent needle-like Gaussians.
        
        Cholesky format: [L00, L10, L11] where L = [[L00, 0], [L10, L11]]
        Covariance: Cov = L @ L.T = [[L00², L00*L10], [L00*L10, L10² + L11²]]
        Effective rank: erank = exp(H(q)) where q = normalized eigenvalues
        - For 2D: erank ∈ [1, 2], where 2 = circle, 1 = needle
        - erank = exp(H(q)) where q_i = λ_i / Σλ_j (normalized eigenvalues)
        - H = Shannon entropy = -Σ q_i log(q_i)
        - Penalize erank → 1 to prevent needles
        Loss: L = -log(erank - 1 + ε)
        Penalizes exponentially as erank → 1 (needles)
        
        Reference: "Effective Rank Analysis and Regularization for 3D Gaussian Splatting"
        """
        reg_dict = {}
        reg_loss = 0.0
        eps = 1e-7
        
        L00, L10, L11 = cholesky[..., 0], cholesky[..., 1], cholesky[..., 2]

        L00_sq, L10_sq, L11_sq = L00.pow(2), L10.pow(2), L11.pow(2)
        trace = L00_sq + L10_sq + L11_sq
        det = (L00 * L11).pow(2)
        discriminant = (trace.pow(2) - 4 * det).clamp(min=eps)
        
        lambda1 = (trace + discriminant.sqrt()) / 2
        lambda2 = ((trace - discriminant.sqrt()) / 2).clamp(min=eps)
        
        total = lambda1 + lambda2
        q1 = lambda1 / total
        q2 = lambda2 / total

        entropy = -(q1 * torch.log(q1.clamp(min=eps)) + q2 * torch.log(q2.clamp(min=eps)))
        erank = torch.exp(entropy)

        if update_adaptive:
            scaling_proxy = torch.stack([lambda1.sqrt(), lambda2.sqrt()], dim=-1)
            self._update_adaptive_targets(erank, scaling_proxy)
        
        reg_dict['erank_mean'] = erank.mean().item()
        reg_dict['erank_min'] = erank.min().item()
        
        erank_weight = self.cov_reg_cfg.get('erank_weight', 0.1)
        min_erank, _ = self._get_reg_targets()
        mode = self.cov_reg_cfg.get('mode', 'all')
        
        # Track needle fraction for monitoring
        # needle_fraction = (erank < min_erank).float().mean()
        # reg_dict['needle_fraction'] = needle_fraction.item()
        
        if mode == 'all':
            # ============================================
            # MODE: ALL (Original paper approach)
            # ============================================
            # Penalizes ALL Gaussians based on how far from circular
            # Loss = max(-log(erank - 1 + ε), 0)
            # More aggressive - forces all Gaussians toward circular
            erank_loss = F.relu(-torch.log((erank - 1).clamp(min=eps))).mean()
            
        elif mode == 'threshold':
            # ============================================
            # MODE: THRESHOLD (Simple threshold-based)
            # ============================================
            # Only penalize Gaussians below min_erank
            # Allows ellipses, only prevents extreme needles
            # Loss = relu(min_erank - erank)²
            erank_loss = F.relu(min_erank - erank).pow(2).mean()
            
        else:  # mode == 'quantile' (default)
            # ============================================
            # MODE: QUANTILE (Adaptive, most elegant)
            # ============================================
            # Only penalize the WORST k% of Gaussians
            # Naturally adapts to number of Gaussians
            # Allows natural distribution of shapes
            penalty_quantile = self.cov_reg_cfg.get('penalty_quantile', 0.1)
            
            erank_flat = erank.reshape(-1)
            N = erank_flat.shape[0]
            k = max(1, int(penalty_quantile * N))
            worst_eranks, _ = erank_flat.topk(k, largest=False)
            
            # Log-barrier shifted to threshold
            margin = (worst_eranks - 1) / (min_erank - 1 + eps)
            erank_loss = F.relu(-torch.log(margin.clamp(min=eps))).mean()
        
        reg_dict['erank_loss'] = erank_loss.item()
        reg_loss = reg_loss + erank_weight * erank_loss
        
        return reg_loss, reg_dict
        
    def make_datasets(self):
        super().make_datasets()

        def get_vislist(dataset, n_vis=32):
            ids = torch.arange(n_vis) * (len(dataset) // n_vis)
            return [dataset[i] for i in ids]

        if hasattr(self, 'train_loader'):
            self.vislist_train = get_vislist(self.train_loader.dataset)
        if hasattr(self, 'test_loader'):
            self.vislist_test = get_vislist(self.test_loader.dataset)

    def make_model(self, model_spec=None, load_sd=False):
        """Override to log model statistics at initialization."""
        super().make_model(model_spec, load_sd)
        
        # Log model stats at initialization
        if self.is_master:
            stats = self.get_model_stats()
            self.log(f"\n{'='*60}")
            self.log(f"MODEL STATISTICS")
            self.log(f"{'='*60}")
            self.log(f"  HyperNet #Params:  {stats['hypernet_params']:,} ({stats['hypernet_params']/1e6:.2f}M)")
            self.log(f"  Repr. #Params:     {stats['repr_params']:,} ({stats['repr_params']/1e3:.1f}K per video)")
            self.log(f"{'='*60}\n")

    def save_checkpoint(self, filename):
        """Override to save training stats for resume compatibility."""
        if not self.is_master:
            return
        
        import os.path as osp
        
        model_spec = self.cfg['model']
        model_spec['sd'] = self.model.state_dict()
        optimizer_spec = self.cfg['optimizer']
        optimizer_spec['sd'] = self.optimizer.state_dict()
        
        checkpoint = {
            'epoch': self.epoch,
            'model': model_spec,
            'optimizer': optimizer_spec,
            'cfg': self.cfg,
            'training_stats': {
                'total_train_time': self.total_train_time,
            }
        }
        if self.adaptive_reg:
            checkpoint['adaptive_reg'] = {
                'min_erank': self.adaptive_min_erank,
                'max_scale': self.adaptive_max_scale,
            }
        torch.save(checkpoint, osp.join(self.cfg['save_path'], filename))

    @torch.no_grad()
    def save_compressed_params(self, dataloader, output_path, max_videos=None):
        """Run inference and save Gaussian parameters in target low precision.

        Produces a file that stores Gaussian params directly in the target
        precision (fp16/fp8/fp4) — no post-training compression needed.
        """
        import os.path as osp

        if not self.ppq.enabled:
            self.log('[PPQ] Progressive precision not enabled, skipping compressed save')
            return

        self.model_ddp.eval()
        model = self.model_ddp.module if hasattr(self.model_ddp, 'module') else self.model_ddp

        all_compressed, all_metadata = [], []
        for batch_idx, data in enumerate(dataloader):
            if max_videos is not None and batch_idx * data['inp'].shape[0] >= max_videos:
                break
            data_cuda = {k: v.cuda(non_blocking=True) for k, v in data.items() if k != 'gt'}
            with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=self.amp_dtype):
                _, params = model(data_cuda)
            params_fp32 = {k: v.float() for k, v in params.items()}
            compressed, meta = self.ppq.compress_params(params_fp32)
            all_compressed.append(compressed)
            all_metadata.append(meta)

        save_path = osp.join(self.cfg['save_path'], output_path)
        torch.save({'compressed': all_compressed, 'metadata': all_metadata,
                     'precision': self.ppq.target_precision}, save_path)

        stats = self.ppq.get_storage_stats(params_fp32)
        self.log(f'[PPQ] Saved compressed params to {save_path} '
                 f'({stats["precision"]}, {stats["compression_ratio"]:.1f}x vs fp32)')

    def load_checkpoint(self, model):
        """Override to restore training stats for resume compatibility."""
        import os.path as osp
        
        checkpoint = torch.load(osp.join(self.cfg['save_path'], self.cfg['resume']), map_location='cpu')

        self.resume_epoch = checkpoint["epoch"]
        print(f"Resume epoch is {self.resume_epoch}")

        model.load_state_dict(checkpoint["model"]['sd'])

        self.cfg['optimizer']
        self.cfg['optimizer']['sd'] = checkpoint["optimizer"]['sd']
        
        # Restore training stats
        if 'training_stats' in checkpoint:
            stats = checkpoint['training_stats']
            self.total_train_time = stats.get('total_train_time', 0.0)
            print(f"Restored training time: {self.total_train_time / 3600:.2f} hours")
        else:
            # Legacy checkpoint without stats - estimate from epoch count
            # This is a rough estimate assuming ~X seconds per epoch
            print("Warning: No training_stats in checkpoint, starting time from 0")
            self.total_train_time = 0.0

        if self.adaptive_reg and 'adaptive_reg' in checkpoint:
            ar = checkpoint['adaptive_reg']
            self.adaptive_min_erank = float(ar['min_erank'])
            self.adaptive_max_scale = float(ar['max_scale'])
            print(f"Restored adaptive reg: "
                  f"min_erank={self.adaptive_min_erank:.4f}, "
                  f"max_scale={self.adaptive_max_scale:.1f}")

        return model

    def adjust_learning_rate(self):
        """
        Warmup + Cosine Annealing learning rate schedule.
        
        - Warmup: Linear increase from 0 to base_lr over warmup_epochs
        - Cosine: Smooth decay from base_lr to min_lr over remaining epochs
        
        Config options (in cfg['lr_schedule']):
            warmup_epochs: Number of warmup epochs (default: 10)
            min_lr_ratio: min_lr = base_lr * min_lr_ratio (default: 0.01)
            schedule: 'cosine' (default), 'step', 'smooth_step', or 'constant'
            original_max_epoch: For extended training - the original max_epoch used
                               to calculate the schedule. If set, epochs > original_max_epoch
                               will use min_lr (or continue with extended schedule).
            extended_min_lr_ratio: For seamless cosine continuation. If set along with
                               original_max_epoch, epochs > original_max_epoch will use
                               a NEW cosine decay from previous min_lr to this new target.
        
        Works correctly with resume: uses self.epoch which is restored from checkpoint.
        
        Extended Training Support:
        
            Option 1: Constant LR after original schedule
            ----------------------------------------------
            lr_schedule:
              schedule: cosine
              original_max_epoch: 400  # Original training was 400 epochs
              min_lr_ratio: 0.1       # min_lr = 1e-4 (with base_lr=1e-3)
            max_epoch: 800
            
            LR: 1e-3 --cosine--> 1e-4 (epoch 1-400) --> 1e-4 constant (epoch 401-800)
            
            Option 2: Seamless cosine continuation
            --------------------------------------
            lr_schedule:
              schedule: cosine
              original_max_epoch: 400   # Original training was 400 epochs  
              min_lr_ratio: 0.1         # Phase 1: 1e-3 -> 1e-4
              extended_min_lr_ratio: 0.01  # Phase 2: 1e-4 -> 1e-5
            max_epoch: 800
            
            LR: 1e-3 --cosine--> 1e-4 (epoch 1-400) --cosine--> 1e-5 (epoch 401-800)
            
            This creates a seamless two-phase cosine decay!
        """
        # Reset batch counter at start of each epoch
        self.batch_idx = 0
        
        base_lr = self.cfg['optimizer']['args']['lr']
        max_epoch = self.cfg['max_epoch']
        
        # Get schedule config with defaults
        lr_cfg = self.cfg.get('lr_schedule', {})
        schedule = lr_cfg.get('schedule', 'step')
        warmup_epochs = lr_cfg.get('warmup_epochs', 0)
        min_lr_ratio = lr_cfg.get('min_lr_ratio', 0.1)
        min_lr = base_lr * min_lr_ratio
        
        # Support for extended training: use original_max_epoch for schedule calculation
        # Epochs beyond original_max_epoch will either use min_lr or continue with new cosine
        original_max_epoch = lr_cfg.get('original_max_epoch', None)
        extended_min_lr_ratio = lr_cfg.get('extended_min_lr_ratio', None)  # For seamless continuation
        
        if original_max_epoch is not None and self.epoch > original_max_epoch:
            if extended_min_lr_ratio is not None:
                # Seamless cosine continuation: decay from previous min_lr to new target
                # Previous min_lr becomes the new base_lr for extended phase
                extended_base_lr = min_lr  # Start from where we left off
                extended_min_lr = base_lr * extended_min_lr_ratio  # New target (e.g., 0.01 = 1e-5 if base was 1e-3)
                
                # Calculate progress within the extended phase
                extended_epochs = max_epoch - original_max_epoch
                extended_progress = (self.epoch - original_max_epoch) / max(1, extended_epochs)
                extended_progress = min(1.0, max(0.0, extended_progress))
                
                # Cosine decay from extended_base_lr to extended_min_lr
                lr = extended_min_lr + 0.5 * (extended_base_lr - extended_min_lr) * (1 + math.cos(math.pi * extended_progress))
            else:
                # No extended schedule: use constant min_lr
                lr = min_lr
            
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
            self.log_temp_scalar('lr', lr)
            return
        
        # Use original_max_epoch for schedule calculation if set
        schedule_max_epoch = original_max_epoch if original_max_epoch is not None else max_epoch
        
        if schedule == 'constant':
            # No decay, useful for debugging
            lr = base_lr
            
        elif schedule == 'step':
            # Original step decay (for backward compatibility)
            step_epoch = lr_cfg.get('step_epoch', 0.8)  # Fraction of schedule_max_epoch
            step_factor = lr_cfg.get('step_factor', 0.1)
            if self.epoch <= round(schedule_max_epoch * step_epoch):
                lr = base_lr
            else:
                lr = base_lr * step_factor
                
        elif schedule == 'smooth_step':
            step_epoch = lr_cfg.get('step_epoch', 0.8)  # When to start decay
            decay_start = round(schedule_max_epoch * step_epoch)
            
            if self.epoch <= decay_start:
                lr = base_lr
            else:
                # Cosine decay from base_lr to min_lr over remaining epochs
                decay_epochs = schedule_max_epoch - decay_start
                progress = (self.epoch - decay_start) / max(1, decay_epochs)
                progress = min(1.0, max(0.0, progress))
                lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))
                
        elif schedule == 'cosine':
            # Warmup + Cosine Annealing (recommended for stability)
            if self.epoch < warmup_epochs:
                # Linear warmup: 0 -> base_lr
                # epoch 1 -> base_lr * 1/warmup_epochs
                # epoch warmup_epochs -> base_lr
                lr = base_lr * self.epoch / warmup_epochs
                # Ensure minimum LR during warmup to avoid zero gradients
                lr = max(lr, min_lr)
            else:
                # Cosine annealing: base_lr -> min_lr
                progress = (self.epoch - warmup_epochs) / max(1, schedule_max_epoch - warmup_epochs)
                # Clamp progress to [0, 1] for safety (in case epoch > schedule_max_epoch)
                progress = min(1.0, max(0.0, progress))
                lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))
        else:
            raise ValueError(f"Unknown lr schedule: {schedule}")
        
        # Apply learning rate to all parameter groups
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        
        self.log_temp_scalar('lr', lr)
        
        # Log schedule info on first epoch (helps debugging)
        if self.epoch == 1 and self.is_master:
            self.log(f"[LR Schedule] type={schedule}, base_lr={base_lr:.2e}, "
                    f"min_lr={min_lr:.2e}, warmup={warmup_epochs} epochs")

    def _iter_step(self, data, is_train):
        data = {k: v.cuda() for k, v in data.items()}
        gt = data.pop('gt')

        # NOTE: Gaussian rasterization (gsplat) requires fp32, so we only
        # autocast the transformer part
        # Force flash attention when AMP is enabled to reduce memory usage
        with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=self.amp_dtype):
            gaussian_model, params = self.model_ddp(data)
        
        # Cast params back to fp32 for gsplat CUDA kernels (they don't support bf16/fp16)
        params_fp32 = {k: v.float() for k, v in params.items()}
        
        # Progressive precision: inject fake quantization noise (STE gradients)
        if self.ppq.enabled:
            progress = self.epoch / max(self.cfg['max_epoch'], 1)
            params_fp32 = self.ppq(params_fp32, progress)
        
        pred_dict = gaussian_model(params=params_fp32)
        pred = pred_dict['render']  # Shape: (B, C, H, W)
        B, C, H, W = pred.shape
        T=1 # hack for now

        pred = pred.view(B, T, C, H, W)
        
        # Reshape for frame-level loss calculation
        pred = einops.rearrange(pred, 'b t c h w -> b t h w c')#b=B*num_frames, t=1, h=H, w=W, c=C
        gt = einops.rearrange(gt, 'b c t h w -> b t h w c')#b=B, t=num_frames, h=H, w=W, c=C
        gt = gt.reshape(B, T, H, W, C)#b=B*num_frames, t=1, h=H, w=W, c=C
        
        # Loss calculation
        mses = ((pred - gt)**2).reshape(B, -1).mean(dim=-1)
        recon_loss = mses.mean()
        psnr = (-10 * torch.log10(mses)).mean()
        ssim_v = ssim(
            pred.flatten(0, 1).permute(0, 3, 1, 2).contiguous(),  # [B*T, C, H, W]
            gt.flatten(0, 1).permute(0, 3, 1, 2).contiguous(),  # [B*T, C, H, W]
            data_range=1,
            size_average=True,
        )
        # Effective rank regularization (prevents needle collapse)
        cov_reg_loss = 0.0
        cov_reg_dict = {}
        cov_reg_enabled = self.cov_reg_cfg.get('enabled', False)
        should_log_stats = (self.batch_idx == 0)  # Once per epoch
        
        if cov_reg_enabled or should_log_stats:
            if 'scaling_t' in pred_dict:
                s_sp = pred_dict['scaling'] if cov_reg_enabled else pred_dict['scaling'].detach()
                s_t = pred_dict['scaling_t'] if cov_reg_enabled else pred_dict['scaling_t'].detach()
                cov_reg_loss, cov_reg_dict = self.compute_covariance_regularization_3d(
                    s_sp, s_t, update_adaptive=is_train)
            elif 'cholesky' in params_fp32:
                data_for_reg = pred_dict['cholesky'] if cov_reg_enabled else pred_dict['cholesky'].detach()
                cov_reg_loss, cov_reg_dict = self.compute_covariance_regularization(
                    data_for_reg, update_adaptive=is_train)
            elif 'scaling' in params_fp32:
                data_for_reg = pred_dict['scaling'] if cov_reg_enabled else pred_dict['scaling'].detach()
                cov_reg_loss, cov_reg_dict = self.compute_covariance_regularization_scaling(
                    data_for_reg, update_adaptive=is_train)
        
        loss = recon_loss + cov_reg_loss if cov_reg_enabled else recon_loss

        # Subclass hook (default no-op, see `compute_extra_losses`). Added for
        # the GP-trajectory / Vecchia-rate experiments; base behaviour unchanged.
        extra_loss, extra_dict = self.compute_extra_losses(params_fp32, pred_dict, is_train)
        if torch.is_tensor(extra_loss):
            loss = loss + extra_loss
        
        if is_train:
            self.batch_idx += 1
            
            if self.batch_idx == 1 and self.is_master:
                if 'all_gaussian_params' in params_fp32 and 'scaling_t' in pred_dict:
                    msg = (f'[Batch {self.batch_idx}] 3D Gaussian activated param ranges - '
                           f'means3d: [{pred_dict["means3d"].min().item():.3f}, {pred_dict["means3d"].max().item():.3f}], '
                           f'scaling_s: [{pred_dict["scaling"].min().item():.2f}, {pred_dict["scaling"].max().item():.2f}], '
                           f'scaling_t: [{pred_dict["scaling_t"].min().item():.2f}, {pred_dict["scaling_t"].max().item():.2f}], '
                           f'rotation: [{pred_dict["rotation"].min().item():.2f}, {pred_dict["rotation"].max().item():.2f}], '
                           f'velocity: [{pred_dict["velocity"].min().item():.3f}, {pred_dict["velocity"].max().item():.3f}]')
                    if 'base_opacity' in pred_dict:
                        msg += f', base_opacity: [{pred_dict["base_opacity"].min().item():.3f}, {pred_dict["base_opacity"].max().item():.3f}]'
                    if 'color_drift' in pred_dict:
                        msg += f', color_drift: [{pred_dict["color_drift"].min().item():.4f}, {pred_dict["color_drift"].max().item():.4f}]'
                    self.log(msg)
                elif 'xyz' in params_fp32:
                    xyz_act = torch.tanh(params_fp32['xyz'])
                    rgb_act = torch.sigmoid(params_fp32['features_dc'])
                    if 'cholesky' in params_fp32:
                        chol = params_fp32['cholesky']
                        L00 = F.softplus(chol[..., 0]) + 0.5
                        L11 = F.softplus(chol[..., 2]) + 0.5
                        self.log(f'[Batch {self.batch_idx}] Activated param range - '
                                f'xyz: [{xyz_act.min().item():.3f}, {xyz_act.max().item():.3f}], '
                                f'L00: [{L00.min().item():.2f}, {L00.max().item():.2f}], '
                                f'L10: [{chol[..., 1].min().item():.2f}, {chol[..., 1].max().item():.2f}], '
                                f'L11: [{L11.min().item():.2f}, {L11.max().item():.2f}], '
                                f'rgb: [{rgb_act.min().item():.3f}, {rgb_act.max().item():.3f}]')
                    elif 'scaling' in params_fp32 and 'rotation' in params_fp32:
                        scaling_act = params_fp32['scaling'].abs() + 0.5
                        rotation_act = torch.sigmoid(params_fp32['rotation']) * 2 * 3.14159265
                        self.log(f'[Batch {self.batch_idx}] Activated param range - '
                                f'xyz: [{xyz_act.min().item():.3f}, {xyz_act.max().item():.3f}], '
                                f'scaling: [{scaling_act.min().item():.2f}, {scaling_act.max().item():.2f}], '
                                f'rotation: [{rotation_act.min().item():.2f}, {rotation_act.max().item():.2f}], '
                                f'rgb: [{rgb_act.min().item():.3f}, {rgb_act.max().item():.3f}]')
                        if 'opacity' in params_fp32:
                            opacity_act = torch.sigmoid(params_fp32['opacity'])
                            self.log(f'  opacity: [{opacity_act.min().item():.3f}, {opacity_act.max().item():.3f}]')

                model = self.model_ddp.module if hasattr(self.model_ddp, 'module') else self.model_ddp
                if hasattr(model, 'base_params'):
                    for name, param in model.base_params.items():
                        self.log(f'  base_{name}: min={param.min().item():.4f}, max={param.max().item():.4f}, '
                                f'mean={param.mean().item():.4f}, std={param.std().item():.4f}')

            # Log progressive precision stats (once per epoch)
            if self.ppq.enabled and self.batch_idx == 1 and self.is_master:
                prec, blend = self.ppq.get_precision_for_progress(
                    self.epoch / max(self.cfg['max_epoch'], 1))
                self.log(f'[PPQ] epoch={self.epoch} precision={prec} blend={blend:.2f}')
                self.log_temp_scalar('ppq/precision_bits',
                                     {'fp32': 32, 'fp16': 16, 'fp8': 8, 'fp4': 4}.get(prec, 32))
                storage = self.ppq.get_storage_stats(params_fp32)
                self.log_temp_scalar('ppq/storage_mb', storage['storage_mb'])
                self.log_temp_scalar('ppq/compression_ratio', storage['compression_ratio'])

            # Mixed precision backward with gradient scaling
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model_ddp.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)

            self.log_temp_scalar('recon_loss', recon_loss.item())
            if cov_reg_dict and should_log_stats:
                for key, value in cov_reg_dict.items():
                    self.log_temp_scalar(f'cov_reg/{key}', value)
            if torch.is_tensor(cov_reg_loss) and cov_reg_loss > 0:
                self.log_temp_scalar('cov_reg_loss', cov_reg_loss.item())
            for key, value in extra_dict.items():
                self.log_temp_scalar(key, value)

        return {'loss': loss.item(), 'psnr': psnr.item(), 'ssim': ssim_v.item()}

    def compute_extra_losses(self, params_fp32, pred_dict, is_train):
        """Hook for subclasses to add loss terms in `_iter_step`.

        Returns (extra_loss, scalars_to_log). The base trainer returns
        (None, {}) so existing configs are unaffected.
        """
        return None, {}

    def train_step(self, data):
        return self._iter_step(data, is_train=True)

    def evaluate_step(self, data):
        with torch.no_grad():
            return self._iter_step(data, is_train=False)

    def train_epoch(self):
        """Override to track training time."""
        import time as time_module
        epoch_start = time_module.time()
        
        # Call parent train_epoch
        super().train_epoch()
        
        # Accumulate training time
        epoch_time = time_module.time() - epoch_start
        self.total_train_time += epoch_time

    def evaluate_epoch(self):
        """Override to store evaluation metrics for benchmark summary."""
        self.model_ddp.eval()
        ave_scalars = dict()

        pbar = self.test_loader
        if self.is_master:
            pbar = tqdm(pbar, desc='eval', leave=False)

        t1 = time.perf_counter()
        for data in pbar:
            t0 = time.perf_counter()
            self.t_data += t0 - t1
            ret = self.evaluate_step(data)
            self.t_model += time.perf_counter() - t0

            B = len(next(iter(data.values())))
            for k, v in ret.items():
                if ave_scalars.get(k) is None:
                    ave_scalars[k] = utils.Averager()
                ave_scalars[k].add(v, n=B)

            t1 = time.perf_counter()

        if self.distributed:
            dist.barrier()
            self.sync_ave_scalars_(ave_scalars)

        logtext = 'eval:'
        for k, v in ave_scalars.items():
            logtext += f' {k}={v.item():.4f}'
            self.log_temp_scalar('test/' + k, v.item())
        self.log_buffer.append(logtext)
        
        # Store last evaluation metrics for benchmark summary
        self.last_eval_psnr = ave_scalars.get('psnr', utils.Averager()).item() if 'psnr' in ave_scalars else None
        self.last_eval_ssim = ave_scalars.get('ssim', utils.Averager()).item() if 'ssim' in ave_scalars else None
        
        # Log benchmark summary at end of training (last epoch)
        max_epoch = self.cfg.get('max_epoch', 100)
        benchmark_epoch = self.cfg.get('benchmark_epoch', max_epoch)
        if self.epoch == benchmark_epoch or self.epoch == max_epoch:
            self.log_benchmark_summary(
                eval_psnr=self.last_eval_psnr,
                eval_ssim=self.last_eval_ssim
            )
            # Save compressed Gaussian params at end of training
            if self.ppq.enabled and self.is_master:
                self.save_compressed_params(
                    self.test_loader,
                    f'compressed_params_{self.ppq.target_precision}_epoch{self.epoch}.pth',
                    max_videos=self.cfg.get('progressive_precision', {}).get('save_max_videos', 64),
                )

    def _gen_vis_result(self, tag, vislist):
        pred_value_range = (0, 1)
        self.model_ddp.eval()
        res = []
        
        for data in vislist:
            data = {k: v.unsqueeze(0).cuda() if k != 'label' else v for k, v in data.items()}
            gt = data.pop('gt')[0]

            with torch.no_grad():
                gaussian_model, params = self.model_ddp(data)
                pred_dict = gaussian_model(params=params)
                pred = pred_dict['render'] # Shape: (B*T, C, H, W) # B=1, T=T
                # Interpolate from 64x64 to 256x256
                pred = F.interpolate(pred, size=(256, 256), mode='bilinear', align_corners=False)
                pred = einops.rearrange(pred.clamp(*pred_value_range), 't c h w -> c t h w')
            rand_num = random.randrange(gt.shape[1]) 
            res.append(gt[:, rand_num, :, :])
            res.append(pred[:, rand_num, :, :])

        res = torch.stack(res)
        res = res.detach().cpu()
        imggrid = torchvision.utils.make_grid(res, normalize=True, value_range=pred_value_range)

        if self.enable_tb:
            self.writer.add_image(tag, imggrid, self.epoch)
        if self.enable_wandb:
            wandb.log({tag: wandb.Image(imggrid)}, step=self.epoch)

    def visualize_epoch(self):
        if hasattr(self, 'vislist_train'):
            self._gen_vis_result('vis_train_dataset', self.vislist_train)
        if hasattr(self, 'vislist_test'):
            self._gen_vis_result('vis_test_dataset', self.vislist_test)

    def evaluate_quantized_epoch(self):
        """
        Evaluate quantized model performance.
        Call this periodically to monitor compression-quality tradeoff.        
        """
        quant_cfg = self.cfg.get('quantization', {})
        if not quant_cfg.get('enabled', False):
            return
        
        quant_bits = quant_cfg.get('bits', [8])
        exclude_encoder = quant_cfg.get('exclude_encoder', False)
        
        self.model_ddp.eval()
        
        # Get original model (unwrap DDP if needed)
        if hasattr(self.model_ddp, 'module'):
            original_model = self.model_ddp.module
        else:
            original_model = self.model_ddp
        
        for quant_bit in quant_bits:
            # Create quantized model using HNeRV's quant_model approach
            quantizer = HypernetworkQuantizer(
                original_model,
                quant_model_bit=quant_bit,
                exclude_encoder=exclude_encoder
            )
            
            quant_model = quantizer.get_quantized_model()
            quant_model.eval()
            quant_model.cuda()
            
            # Evaluate quantized model on test set
            quant_metrics = self._evaluate_model_on_loader(quant_model, self.test_loader)
            
            # Get compression stats with Huffman coding
            comp_stats = quantizer.get_compression_stats(use_huffman=True)
            
            # Log metrics
            self.log_temp_scalar(f'quant_{quant_bit}bit/psnr', quant_metrics['psnr'])
            self.log_temp_scalar(f'quant_{quant_bit}bit/loss', quant_metrics['loss'])
            self.log_temp_scalar(f'quant_{quant_bit}bit/compression_ratio', comp_stats['compression_ratio'])
            self.log_temp_scalar(f'quant_{quant_bit}bit/quantized_size_mb', comp_stats['quant_size_mb'])
            self.log_temp_scalar(f'quant_{quant_bit}bit/total_bits', comp_stats['total_bits'])
            self.log_temp_scalar(f'quant_{quant_bit}bit/total_bits_per_param', comp_stats['total_bits_per_param'])
            self.log_temp_scalar(f'quant_{quant_bit}bit/huffman_size_mb', comp_stats['huffman_size_mb'])
            self.log_temp_scalar(f'quant_{quant_bit}bit/huffman_compression_ratio', comp_stats['huffman_compression_ratio'])
            
            self.log_buffer.append(
                f"quant_{quant_bit}bit: psnr={quant_metrics['psnr']:.2f}, "
                f"quantized_size_mb={comp_stats['quant_size_mb']:.2f}MB, "
                f"ratio={comp_stats['compression_ratio']:.2f}x, "
                f"huffman_size_mb={comp_stats['huffman_size_mb']:.2f}MB, "
                f"huffman_compression_ratio={comp_stats['huffman_compression_ratio']:.2f}x"
            )
            
            # Cleanup
            del quantizer, quant_model
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _evaluate_model_on_loader(self, model, dataloader, max_batches=None):
        """Helper to evaluate a model on a dataloader."""
        model.eval()
        total_psnr = 0.0
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, data in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            
            data = {k: v.cuda(non_blocking=True) for k, v in data.items()}
            gt = data.pop('gt')
            
            # Forward pass
            gaussian_model, params = model(data)
            pred_dict = gaussian_model(params=params)
            pred = pred_dict['render']  # (B*T, C, H, W)
            
            BT, C, H, W = pred.shape
            
            # Reshape gt to match: (B, C, T, H, W) -> (B*T, C, H, W)
            gt_flat = gt.permute(0, 2, 1, 3, 4).reshape(BT, C, H, W)
            
            # Compute MSE efficiently
            diff = pred - gt_flat
            mses = (diff * diff).view(BT, -1).mean(dim=-1)
            
            psnr = (-10 * torch.log10(mses.clamp(min=1e-10))).mean().item()
            loss = mses.mean().item()
            
            total_psnr += psnr
            total_loss += loss
            num_batches += 1
        
        # Return average metrics
        return {
            'psnr': total_psnr / max(num_batches, 1),
            'loss': total_loss / max(num_batches, 1),
        }

    def get_model_stats(self):
        """
        Get model statistics including parameter counts.
        
        Returns dict with:
        - hypernet_params: Number of parameters in the hypernetwork
        - repr_params: Number of parameters in the Gaussian representation per video
        - total_params: Total trainable parameters
        """
        # Unwrap DDP if needed
        model = self.model_ddp.module if hasattr(self.model_ddp, 'module') else self.model_ddp
        
        # Total hypernetwork parameters
        hypernet_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # Representation parameters (Gaussians per video)
        # This is num_points × params_per_point
        if hasattr(model, 'param_shapes'):
            repr_params = sum(shape[0] * shape[1] for shape in model.param_shapes.values())
        elif hasattr(model, 'gaussian_net_cfg'):
            num_points = model.gaussian_net_cfg['args'].get('num_points', 0)
            # Default: xyz(2) + features(3) + scaling(2) + rotation(1) = 8 params per point
            params_per_point = 8
            repr_params = num_points * params_per_point
        else:
            repr_params = 0
        
        return {
            'hypernet_params': hypernet_params,
            'repr_params': repr_params,
            'total_params': hypernet_params,
        }

    @torch.no_grad()
    def benchmark_throughput(self, num_warmup=10, num_iterations=50):
        """
        Benchmark encode and decode throughput.
        
        Measures:
        - Encode time: Time to predict Gaussian parameters from video (hypernetwork forward)
        - Decode time: Time to render Gaussians to pixels (rasterization)
        - Decode VPS: Videos per second for decoding
        
        Args:
            num_warmup: Number of warmup iterations
            num_iterations: Number of timed iterations
            
        Returns dict with timing statistics.
        """
        self.model_ddp.eval()
        model = self.model_ddp.module if hasattr(self.model_ddp, 'module') else self.model_ddp
        
        # Get a sample batch from test loader
        data_iter = iter(self.test_loader)
        sample_data = next(data_iter)
        sample_data = {k: v.cuda(non_blocking=True) for k, v in sample_data.items()}
        gt = sample_data.pop('gt')
        
        B, C, T, H, W = sample_data['inp'].shape
        
        # Warmup
        for _ in range(num_warmup):
            with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=self.amp_dtype):
                gaussian_model, params = model(sample_data)
            params_fp32 = {k: v.float() for k, v in params.items()}
            _ = gaussian_model(params=params_fp32)
        
        torch.cuda.synchronize()
        
        # Benchmark encode (hypernetwork forward)
        encode_times = []
        for _ in range(num_iterations):
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=self.amp_dtype):
                gaussian_model, params = model(sample_data)
            torch.cuda.synchronize()
            encode_times.append(time.perf_counter() - start)
        
        # Benchmark decode (Gaussian rasterization)
        decode_times = []
        params_fp32 = {k: v.float() for k, v in params.items()}
        for _ in range(num_iterations):
            torch.cuda.synchronize()
            start = time.perf_counter()
            _ = gaussian_model(params=params_fp32)
            torch.cuda.synchronize()
            decode_times.append(time.perf_counter() - start)
        
        # Compute statistics
        encode_time_mean = sum(encode_times) / len(encode_times)
        encode_time_std = (sum((t - encode_time_mean) ** 2 for t in encode_times) / len(encode_times)) ** 0.5
        
        decode_time_mean = sum(decode_times) / len(decode_times)
        decode_time_std = (sum((t - decode_time_mean) ** 2 for t in decode_times) / len(decode_times)) ** 0.5
        
        # Videos per second (considering batch size and frames)
        # Each batch processes B videos, each with T frames
        videos_per_batch = B
        frames_per_batch = B * T
        
        decode_vps = videos_per_batch / decode_time_mean  # Videos per second
        decode_fps = frames_per_batch / decode_time_mean  # Frames per second
        encode_vps = videos_per_batch / encode_time_mean
        
        return {
            'encode_time_s': encode_time_mean,
            'encode_time_std': encode_time_std,
            'decode_time_s': decode_time_mean,
            'decode_time_std': decode_time_std,
            'decode_vps': decode_vps,
            'decode_fps': decode_fps,
            'encode_vps': encode_vps,
            'batch_size': B,
            'num_frames': T,
        }

    def log_benchmark_summary(self, eval_psnr=None, eval_ssim=None):
        """
        Log a comprehensive benchmark summary matching the paper table format.
        
        Logs:
        - Training Time (total accumulated)
        - Encode Time (s)
        - Decode VPS
        - HyperN #Params
        - Repr. #Params
        - K400 PSNR
        - K400 SSIM
        """
        if not self.is_master:
            return
        
        # Get model stats
        model_stats = self.get_model_stats()
        
        # Run throughput benchmark
        throughput_stats = self.benchmark_throughput()
        
        # Format parameter counts
        hypernet_params_str = f"{model_stats['hypernet_params'] / 1e6:.1f}M"
        repr_params_str = f"{model_stats['repr_params'] / 1e3:.1f}K"
        
        # Format throughput
        decode_vps_str = f"{throughput_stats['decode_vps']:.1f}"
        encode_time_str = f"{throughput_stats['encode_time_s']:.4f}"
        
        # Build summary string
        summary = "\n" + "=" * 80 + "\n"
        summary += "BENCHMARK SUMMARY (Paper Table Format)\n"
        summary += "=" * 80 + "\n"
        summary += f"{'Metric':<25} {'Value':<20}\n"
        summary += "-" * 45 + "\n"
        summary += f"{'Training Time (h)':<25} {self.total_train_time / 3600:.2f}\n"
        summary += f"{'Encode Time (s)':<25} {encode_time_str}\n"
        summary += f"{'Decode VPS':<25} {decode_vps_str}\n"
        summary += f"{'Decode FPS':<25} {throughput_stats['decode_fps']:.1f}\n"
        summary += f"{'HyperN #Params':<25} {hypernet_params_str}\n"
        summary += f"{'Repr. #Params':<25} {repr_params_str}\n"
        
        if eval_psnr is not None:
            summary += f"{'K400 PSNR':<25} {eval_psnr:.2f}\n"
        if eval_ssim is not None:
            summary += f"{'K400 SSIM':<25} {eval_ssim:.3f}\n"
        
        if self.ppq.enabled:
            summary += "-" * 45 + "\n"
            summary += f"{'PPQ Target':<25} {self.ppq.target_precision}\n"
            summary += f"{'PPQ Repr. Compression':<25} {_BITS['fp32'] / _BITS.get(self.ppq.target_precision, 32):.0f}x\n"
            repr_bits = model_stats['repr_params'] * _BITS.get(self.ppq.target_precision, 32)
            summary += f"{'PPQ Repr. Size / video':<25} {repr_bits / (8 * 1024):.1f} KB\n"
        
        summary += "=" * 80 + "\n"
        
        # Log to file and tensorboard/wandb
        self.log(summary)
        
        # Log individual metrics
        self.log_temp_scalar('benchmark/training_time_h', self.total_train_time / 3600)
        self.log_temp_scalar('benchmark/encode_time_s', throughput_stats['encode_time_s'])
        self.log_temp_scalar('benchmark/decode_vps', throughput_stats['decode_vps'])
        self.log_temp_scalar('benchmark/decode_fps', throughput_stats['decode_fps'])
        self.log_temp_scalar('benchmark/hypernet_params_M', model_stats['hypernet_params'] / 1e6)
        self.log_temp_scalar('benchmark/repr_params_K', model_stats['repr_params'] / 1e3)
        
        return {
            'training_time_h': self.total_train_time / 3600,
            'encode_time_s': throughput_stats['encode_time_s'],
            'decode_vps': throughput_stats['decode_vps'],
            'decode_fps': throughput_stats['decode_fps'],
            'hypernet_params': model_stats['hypernet_params'],
            'repr_params': model_stats['repr_params'],
            'psnr': eval_psnr,
            'ssim': eval_ssim,
        }
