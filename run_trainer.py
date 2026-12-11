"""
    Generate a cfg object according to a cfg file and args, then spawn Trainer(rank, cfg).
"""

import argparse
import os

import yaml
import torch
import torch.multiprocessing as mp

import utils
import trainers


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', required=True, help='Path to training config YAML')
    parser.add_argument('--num-points', '-N', type=int, default=None,
                        help='Override number of 2D Gaussians per frame (updates '
                             'gaussian_net.num_points, num_token_layer, and save_path)')
    parser.add_argument('--save-path', default=None,
                        help='Override save_path from the config YAML')
    parser.add_argument('--max-epoch', type=int, default=None,
                        help='Override max_epoch from the config YAML')
    parser.add_argument('--load-root', default='data')
    parser.add_argument('--save-root', default='save')
    parser.add_argument('--name', '-n', default=None)
    parser.add_argument('--tag', default=None)
    parser.add_argument('--cudnn', action='store_true')
    parser.add_argument('--port-offset', '-p', type=int, default=0)
    parser.add_argument('--wandb-upload', '-w', action='store_true')
    parser.add_argument('--resume', default=None)
    args = parser.parse_args()

    return args


def make_cfg(args):
    with open(args.cfg, 'r') as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)

    def translate_cfg_(d):
        for k, v in d.items():
            if isinstance(v, dict):
                translate_cfg_(v)
            elif isinstance(v, str):
                d[k] = v.replace('$load_root$', args.load_root)
    translate_cfg_(cfg)

    if args.num_points is not None:
        if args.num_points <= 0:
            raise ValueError(f'--num-points must be positive, got {args.num_points}')
        g_args = cfg['model']['args']['gaussian_net']['args']
        orig_n = g_args.get('num_points')
        g_args['num_points'] = args.num_points
        cfg['model']['args']['num_token_layer'] = [args.num_points]
        if args.save_path is None and orig_n is not None and args.num_points != orig_n:
            sp = cfg.get('save_path', 'save')
            token = f'_{orig_n}p'
            cfg['save_path'] = (sp.replace(token, f'_{args.num_points}p', 1)
                                if token in sp else f'{sp}_{args.num_points}p')

    if args.save_path is not None:
        cfg['save_path'] = args.save_path

    if args.max_epoch is not None:
        cfg['max_epoch'] = args.max_epoch

    if args.name is None:
        exp_name = os.path.basename(args.cfg).split('.')[0]
        if args.num_points is not None:
            exp_name += f'_{args.num_points}p'
    else:
        exp_name = args.name
    if args.tag is not None:
        exp_name += '_' + args.tag

    env = dict()
    env['exp_name'] = exp_name
    # Detect number of GPUs - respect CUDA_VISIBLE_DEVICES if set
    local_gpu_count = torch.cuda.device_count()
    env['cudnn'] = args.cudnn
    # Use MASTER_PORT from environment if set, otherwise use default with offset
    env['port'] = os.environ.get('MASTER_PORT', str(29600 + args.port_offset))
    env['wandb_upload'] = args.wandb_upload
    cfg['resume'] = args.resume

    # Detect SLURM multi-node: srun launches one task per node
    slurm_nnodes = int(os.environ.get('SLURM_NNODES', 1))
    if slurm_nnodes > 1:
        env['tot_gpus'] = slurm_nnodes * local_gpu_count
        env['slurm_multinode'] = True
        env['node_rank'] = int(os.environ.get('SLURM_PROCID', 0))
        env['gpus_per_node'] = local_gpu_count
    else:
        env['tot_gpus'] = local_gpu_count
        env['slurm_multinode'] = False

    cfg['env'] = env

    print(f"[Main] Detected {local_gpu_count} local GPU(s), tot_gpus={env['tot_gpus']}, slurm_multinode={env['slurm_multinode']}")
    if 'CUDA_VISIBLE_DEVICES' in os.environ:
        print(f"[Main] CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")

    return cfg


def main_worker(rank, cfg):
    # Enable memory-efficient attention backends BEFORE creating trainer
    # This is critical for AMP training to avoid OOM issues
    # Flash attention is prioritized as it's more memory efficient
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    if rank == 0:  # Only log once
        print(f"[Rank {rank}] Enabled Flash Attention and Memory-Efficient SDP backends")
    
    # TF32 control: Ampere+ GPUs (A100, H100) use TF32 (10-bit mantissa) by
    # default for fp32 matmuls, which can degrade quality in precision-sensitive
    # pipelines like Gaussian rasterization.  Set allow_tf32: false in the config
    # to force full fp32 precision for cross-GPU reproducibility.
    allow_tf32 = cfg.get('allow_tf32', True)
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    if rank == 0:
        print(f"[Rank {rank}] TF32 {'enabled' if allow_tf32 else 'disabled'} "
              f"(matmul + cudnn)")
    
    # Pre-compile gsplat extensions in each worker process to ensure compatibility
    # This handles cases where the main process compilation doesn't work in workers
    if 'gaussian' in cfg.get('trainer', '').lower():
        try:
            # Import gsplat modules to trigger compilation in this worker process
            import gsplat.cuda as _C
            print(f"[Rank {rank}] gsplat CUDA extensions compiled successfully.")
        except Exception as e:
            print(f"[Rank {rank}] Warning: Failed to load gsplat extensions: {e}")
            # Continue anyway - the error will be caught later if it's critical
    
    trainer = trainers.trainers_dict[cfg['trainer']](rank, cfg)
    trainer.run()


def main():
    args = parse_args()

    cfg = make_cfg(args)
    utils.ensure_path(cfg['save_path'])

    if cfg['env'].get('slurm_multinode'):
        gpus_per_node = cfg['env']['gpus_per_node']
        if gpus_per_node > 1:
            # Multi-node, multi-GPU: spawn local workers per node
            mp.spawn(main_worker, args=(cfg,), nprocs=gpus_per_node)
        else:
            # Multi-node, 1 GPU per node: srun task IS the worker
            main_worker(cfg['env']['node_rank'], cfg)
    elif cfg['env']['tot_gpus'] > 1:
        mp.spawn(main_worker, args=(cfg,), nprocs=cfg['env']['tot_gpus'])
    else:
        main_worker(0, cfg)


if __name__ == '__main__':
    main()
