"""
    A basic trainer.

    The general procedure in run() is:
        make_datasets()
            create . train_loader, test_loader, dist_samplers
        make_model()
            create . model_ddp, model
        train()
            create . optimizer, epoch, log_buffer
            for epoch = 1 ... max_epoch:
                adjust_learning_rate()
                train_epoch()
                    train_step()
                evaluate_epoch()
                    evaluate_step()
                visualize_epoch()
                save_checkpoint()
"""

import os
import os.path as osp
import time

import yaml
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import wandb
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel

import datasets
import models
import utils
from trainers import register


@register('base_trainer')
class BaseTrainer():

    def __init__(self, rank, cfg):
        self.cfg = cfg
        env = cfg['env']

        if env.get('slurm_multinode') and env.get('gpus_per_node', 1) > 1:
            self.local_rank = rank
            self.rank = env['node_rank'] * env['gpus_per_node'] + rank
        elif env.get('slurm_multinode'):
            self.local_rank = 0
            self.rank = rank
        else:
            self.local_rank = rank
            self.rank = rank

        self.is_master = (self.rank == 0)
        self.tot_gpus = env['tot_gpus']
        self.distributed = (env['tot_gpus'] > 1)

        # Setup log, tensorboard, wandb
        if self.is_master:
            logger, writer = utils.set_save_dir(cfg['save_path'], replace=False)
            # Don't clobber the original training cfg if it already exists.
            # The first run writes cfg.yaml; later sessions (resume / eval
            # against the same save_path) snapshot to cfg_<timestamp>.yaml so
            # the original training config is preserved on disk.
            cfg_path = osp.join(cfg['save_path'], 'cfg.yaml')
            if not osp.exists(cfg_path):
                with open(cfg_path, 'w') as f:
                    yaml.dump(cfg, f, sort_keys=False)
            else:
                snap = osp.join(cfg['save_path'],
                                'cfg_{}.yaml'.format(time.strftime('%Y%m%d_%H%M%S')))
                with open(snap, 'w') as f:
                    yaml.dump(cfg, f, sort_keys=False)

            self.log = logger.info

            self.enable_tb = True
            self.writer = writer

            if env['wandb_upload']:
                self.enable_wandb = True
                with open('wandb.yaml', 'r') as f:
                    wandb_cfg = yaml.load(f, Loader=yaml.FullLoader)
                os.environ['WANDB_DIR'] = cfg['save_path']
                os.environ['WANDB_NAME'] = env['exp_name']
                os.environ['WANDB_API_KEY'] = wandb_cfg['api_key']
                wandb.init(project=wandb_cfg['project'], entity=wandb_cfg['entity'], config=cfg)
            else:
                self.enable_wandb = False
        else:
            self.log = lambda *args, **kwargs: None
            self.enable_tb = False
            self.enable_wandb = False

        # Setup distributed devices
        torch.cuda.set_device(self.local_rank)
        self.device = torch.device('cuda', torch.cuda.current_device())

        # Log GPU and process information
        if self.is_master:
            self.log(f'GPU Configuration:')
            self.log(f'  - Total GPUs detected: {self.tot_gpus}')
            self.log(f'  - Distributed training: {self.distributed}')
            self.log(f'  - Process rank: {self.rank} (master), local_rank: {self.local_rank}')
            self.log(f'  - Device: {self.device}')
            if self.distributed:
                self.log(f'  - World size: {self.tot_gpus}')
                self.log(f'  - Backend: NCCL')
            # Log CUDA_VISIBLE_DEVICES if set
            if 'CUDA_VISIBLE_DEVICES' in os.environ:
                self.log(f'  - CUDA_VISIBLE_DEVICES: {os.environ["CUDA_VISIBLE_DEVICES"]}')
        else:
            # Non-master processes also print to stdout for verification
            print(f'[Rank {self.rank}] Process started on device: {self.device}')

        if self.distributed:
            # Use MASTER_ADDR from environment if set (for multi-node), otherwise use localhost (single-node)
            master_addr = os.environ.get('MASTER_ADDR', '127.0.0.1')
            dist_url = f"tcp://{master_addr}:{env['port']}"
            # Set timeout to prevent indefinite hangs during initialization and collectives
            from datetime import timedelta
            nccl_timeout = timedelta(minutes=30)
            dist.init_process_group(backend='nccl', init_method=dist_url,
                                    world_size=self.tot_gpus, rank=self.rank,
                                    timeout=nccl_timeout)
            if self.is_master:
                self.log(f'Distributed training enabled with {self.tot_gpus} GPUs.')
                self.log(f'  - Process group initialized successfully')
                self.log(f'  - Communication backend: NCCL')
                self.log(f'  - NCCL timeout: {nccl_timeout}')
                self.log(f'  - Master process (rank 0) on device: {self.device}')

        cudnn.benchmark = env['cudnn']

        self.log(f'Environment setup done.')

    def run(self):
        self.make_datasets()

        if self.cfg.get('eval_model') is not None:
            model_spec = torch.load(self.cfg['eval_model'])['model']
            self.make_model(model_spec, load_sd=True)
            self.epoch = 0
            self.log_buffer = []
            self.t_data, self.t_model = 0, 0
            self.evaluate_epoch()
            self.visualize_epoch()
            self.log(', '.join(self.log_buffer))
        else:
            self.make_model()
            self.train()

        if self.enable_tb:
            self.writer.close()
        if self.enable_wandb:
            wandb.finish()

    def make_datasets(self):
        """
            By default, train dataset performs shuffle and drop_last.
            Distributed sampler will extend the dataset with a prefix to make the length divisible by tot_gpus, samplers should be stored in .dist_samplers.

            Cfg example:

            train/test_dataset:
                name:
                args:
                loader: {batch_size: , num_workers: }
        """
        cfg = self.cfg
        self.dist_samplers = []

        def make_distributed_loader(dataset, batch_size, num_workers, shuffle=False, drop_last=False):
            if self.distributed:
                # Use world_size from process group to ensure correctness
                world_size = dist.get_world_size()
                sampler = DistributedSampler(dataset, shuffle=shuffle, num_replicas=world_size, rank=self.rank)
                per_gpu_batch_size = batch_size // world_size
                num_workers_per_gpu = num_workers // world_size
            else:
                sampler = None
                per_gpu_batch_size = batch_size
                num_workers_per_gpu = num_workers
            loader = DataLoader(
                dataset,
                per_gpu_batch_size,
                drop_last=drop_last,
                sampler=sampler,
                shuffle=(shuffle and (sampler is None)),
                num_workers=num_workers_per_gpu,
                pin_memory=True)
            return loader, sampler

        if cfg.get('train_dataset') is not None:
            train_dataset = datasets.make(cfg['train_dataset'])
            self.log(f'Train dataset: len={len(train_dataset)}')
            l = cfg['train_dataset']['loader']
            total_batch_size = l['batch_size']
            world_size = dist.get_world_size() if self.distributed else 1
            per_gpu_batch_size = total_batch_size // world_size
            self.log(f'  - Total batch size: {total_batch_size}')
            self.log(f'  - Per-GPU batch size: {per_gpu_batch_size}')
            self.log(f'  - Effective total batch size (across {world_size} GPUs): {per_gpu_batch_size * world_size}')
            if per_gpu_batch_size == 0:
                self.log(f'  - ERROR: Per-GPU batch size is 0! Total batch size {total_batch_size} is too small for {world_size} GPUs.')
            self.train_loader, train_sampler = make_distributed_loader(
                train_dataset, total_batch_size, l['num_workers'], shuffle=True, drop_last=True)
            self.dist_samplers.append(train_sampler)

        if cfg.get('test_dataset') is not None:
            test_dataset = datasets.make(cfg['test_dataset'])
            self.log(f'Test dataset: len={len(test_dataset)}')
            l = cfg['test_dataset']['loader']
            self.test_loader, test_sampler = make_distributed_loader(
                test_dataset, l['batch_size'], l['num_workers'], shuffle=False, drop_last=False)
            self.dist_samplers.append(test_sampler)

    def make_model(self, model_spec=None, load_sd=False):

        if model_spec is None:
            model_spec = self.cfg['model']
        model = models.make(model_spec, load_sd=load_sd)
        self.log(f'Model: #params={utils.compute_num_params(model)}')
        # Top-level breakdown (tokenizer / encoder / decoder / wtoken_postfc /
        # gaussian_model). Useful for the capacity-ablation experiments to
        # confirm we hit the targeted ~12M / ~24M / ~48M points.
        try:
            counts = utils.param_count_breakdown(model, top_level_only=True)
            breakdown = ', '.join(
                f'{k}={utils.format_num_params(v)}' for k, v in counts.items())
            self.log(f'Param breakdown: {breakdown}')
        except Exception as e:
            self.log(f'(param breakdown skipped: {e})')

        
        if self.cfg['resume']:
            self.model = self.load_checkpoint(model).cuda() 
        else:   
            self.model = model.cuda()

        if self.distributed:
            self.model = nn.SyncBatchNorm.convert_sync_batchnorm(self.model)
            self.model_ddp  = DistributedDataParallel(self.model, device_ids=[self.local_rank], output_device=self.local_rank)
            self.log(f'Model wrapped with DistributedDataParallel on GPU {self.rank}')
        else:
            self.model_ddp  = self.model
            self.log(f'Model running on single GPU (no DDP)')

     
    def train(self):
        """
            For epochs perform training, evaluation, and visualization.
            Note that ave_scalars update ignores the actual current batch_size.
        """
        cfg = self.cfg

        self.optimizer = utils.make_optimizer(self.model_ddp, cfg['optimizer'], load_sd=(cfg['resume'] is not None))

        max_epoch = cfg['max_epoch']
        eval_epoch = cfg.get('eval_epoch', max_epoch + 1)
        vis_epoch = cfg.get('vis_epoch', max_epoch + 1)
        save_epoch = cfg.get('save_epoch', max_epoch + 1)
        epoch_timer = utils.EpochTimer(max_epoch)

        if hasattr(self, "resume_epoch"):
            start_epoch = self.resume_epoch
        else: 
            start_epoch = 1

        for epoch in range(start_epoch, max_epoch + 1):
            self.epoch = epoch
            self.log_buffer = [f'Epoch {epoch}']

            if self.distributed:
                for sampler in self.dist_samplers:
                    sampler.set_epoch(epoch)
                # Ensure all processes are synchronized before starting epoch
                dist.barrier()

            self.adjust_learning_rate()

            self.t_data, self.t_model = 0, 0
            self.train_epoch()

            if epoch % eval_epoch == 0:
                self.evaluate_epoch()
            
            if epoch % vis_epoch == 0:
                self.visualize_epoch()

            # Quantization evaluation (if enabled in config)
            quant_cfg = cfg.get('quantization', {})
            quant_eval_epoch = quant_cfg.get('eval_epoch', max_epoch + 1)
            if quant_cfg.get('enabled', False) and epoch % quant_eval_epoch == 0:
                if hasattr(self, 'evaluate_quantized_epoch'):
                    self.evaluate_quantized_epoch()

            if epoch % save_epoch == 0:
                self.save_checkpoint(f'epoch-{epoch}.pth')
            self.save_checkpoint('epoch-last.pth')

            # Synchronize all processes before starting next epoch
            # This prevents hangs where some processes advance while others are still saving
            if self.distributed:
                dist.barrier()

            epoch_time, tot_time, est_time = epoch_timer.epoch_done()
            t_data_ratio = self.t_data / (self.t_data + self.t_model)
            self.log_buffer.append(f'{epoch_time} (d {t_data_ratio:.2f}) {tot_time}/{est_time}')
            self.log(', '.join(self.log_buffer))

    def adjust_learning_rate(self):
        base_lr = self.cfg['optimizer']['args']['lr']
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = base_lr
        self.log_temp_scalar('lr', self.optimizer.param_groups[0]['lr'])

    def log_temp_scalar(self, k, v, t=None):
        if t is None:
            t = self.epoch
        if self.enable_tb:
            self.writer.add_scalar(k, v, global_step=t)
        if self.enable_wandb:
            wandb.log({k: v}, step=t)

    def dist_all_reduce_mean_(self, x):
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        x.div_(self.tot_gpus)

    def sync_ave_scalars_(self, ave_scalars):
        for k in ave_scalars.keys():
            x = torch.tensor(ave_scalars[k].item(), dtype=torch.float32, device=self.device)
            self.dist_all_reduce_mean_(x)
            ave_scalars[k].v = x.item()
            ave_scalars[k].n *= self.tot_gpus

    def train_step(self, data):
        data = {k: v.cuda() for k, v in data.items()}
        loss = self.model_ddp(data)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return {'loss': loss.item()}

    def train_epoch(self):
        self.model_ddp.train()
        ave_scalars = dict()

        pbar = self.train_loader
        if self.is_master:
            pbar = tqdm(pbar, desc='train', leave=False)

        t1 = time.time()
        for data in pbar:
            t0 = time.time()
            self.t_data += t0 - t1
            ret = self.train_step(data)
            self.t_model += time.time() - t0

            B = len(next(iter(data.values())))
            for k, v in ret.items():
                if ave_scalars.get(k) is None:
                    ave_scalars[k] = utils.Averager()
                ave_scalars[k].add(v, n=B)

            if self.is_master:
                pbar.set_description(desc=f'train: loss={ret["loss"]:.4f}')
            t1 = time.time()

        if self.distributed:
            # Synchronize before all_reduce to ensure all processes finished their iterations
            dist.barrier()
            self.sync_ave_scalars_(ave_scalars)

        logtext = 'train:'
        for k, v in ave_scalars.items():
            logtext += f' {k}={v.item():.4f}'
            self.log_temp_scalar('train/' + k, v.item())
        self.log_buffer.append(logtext)

    def evaluate_step(self, data):
        data = {k: v.cuda() for k, v in data.items()}
        with torch.no_grad():
            loss = self.model_ddp(data)
        return {'loss': loss.item()}

    def evaluate_epoch(self):
        self.model_ddp.eval()
        ave_scalars = dict()

        pbar = self.test_loader
        if self.is_master:
            pbar = tqdm(pbar, desc='eval', leave=False)

        t1 = time.time()
        for data in pbar:
            t0 = time.time()
            self.t_data += t0 - t1
            ret = self.evaluate_step(data)
            self.t_model += time.time() - t0

            B = len(next(iter(data.values())))
            for k, v in ret.items():
                if ave_scalars.get(k) is None:
                    ave_scalars[k] = utils.Averager()
                ave_scalars[k].add(v, n=B)

            t1 = time.time()

        if self.distributed:
            # Synchronize before all_reduce to ensure all processes finished their iterations
            dist.barrier()
            self.sync_ave_scalars_(ave_scalars)

        logtext = 'eval:'
        for k, v in ave_scalars.items():
            logtext += f' {k}={v.item():.4f}'
            self.log_temp_scalar('test/' + k, v.item())
        self.log_buffer.append(logtext)

    def visualize_epoch(self):
        pass

    def save_checkpoint(self, filename):
        if not self.is_master:
            return
        model_spec = self.cfg['model']
        model_spec['sd'] = self.model.state_dict()
        optimizer_spec = self.cfg['optimizer']
        optimizer_spec['sd'] = self.optimizer.state_dict()
        checkpoint = {
            'epoch': self.epoch,
            'model': model_spec,
            'optimizer': optimizer_spec,
            'cfg': self.cfg,
        }
        torch.save(checkpoint, osp.join(self.cfg['save_path'], filename))


    def load_checkpoint(self, model):

        checkpoint = torch.load(osp.join(self.cfg['save_path'], self.cfg['resume']), map_location='cpu')

        self.resume_epoch = checkpoint["epoch"]
        print("Resume epoch is {}".format(self.resume_epoch))

        model.load_state_dict(checkpoint["model"]['sd'])

        self.cfg['optimizer']
        self.cfg['optimizer']['sd'] = checkpoint["optimizer"]['sd']

        return model