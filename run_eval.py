import argparse
import os
import yaml
from tqdm import tqdm
import einops
import random
from pytorch_msssim import ssim

import torch
import torchvision
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel
import torch.distributed as dist
import torch.nn.functional as F
import torch.nn as nn

import datasets
import models
import utils


class Evaluator:

    def __init__(self, rank, cfg):
        self.rank = rank
        self.cfg = cfg
        self.is_master = rank == 0

        env = cfg["env"]
        self.tot_gpus = env["tot_gpus"]
        self.distributed = env["tot_gpus"] > 1
        self.ckpt_path = env["ckpt_path"]
        self.need_visualize = env["visualize"]
        self.render_size = env.get("render_size", None)

        # Setup log, tensorboard
        if self.is_master:
            logger, writer = utils.set_save_dir(cfg["save_path"])
            self.log = logger.info
            self.enable_tb = True
            self.writer = writer
            self.log(f"Evaluation Config:\n{(cfg)}")
        else:
            self.log = lambda *args, **kwargs: None
            self.enable_tb = False

        # Setup distributed devices
        torch.cuda.set_device(rank)
        self.device = torch.device("cuda", torch.cuda.current_device())

        # Log GPU and process information
        if self.is_master:
            self.log(f"GPU Configuration:")
            self.log(f"  - Total GPUs detected: {self.tot_gpus}")
            self.log(f"  - Distributed evaluation: {self.distributed}")
            self.log(f"  - Process rank: {rank} (master)")
            self.log(f"  - Device: {self.device}")
            if self.distributed:
                self.log(f"  - World size: {self.tot_gpus}")
                self.log(f"  - Backend: NCCL")
            # Log CUDA_VISIBLE_DEVICES if set
            if "CUDA_VISIBLE_DEVICES" in os.environ:
                self.log(f'  - CUDA_VISIBLE_DEVICES: {os.environ["CUDA_VISIBLE_DEVICES"]}')
        else:
            # Non-master processes also print to stdout for verification
            print(f"[Rank {rank}] Process started on device: {self.device}")

        if self.distributed:
            # Use MASTER_ADDR from environment if set (for multi-node), otherwise use localhost (single-node)
            master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
            dist_url = f"tcp://{master_addr}:{env['port']}"
            # Set timeout to prevent indefinite hangs during initialization and collectives
            from datetime import timedelta

            nccl_timeout = timedelta(minutes=30)
            dist.init_process_group(
                backend="nccl",
                init_method=dist_url,
                world_size=self.tot_gpus,
                rank=rank,
                timeout=nccl_timeout,
                device_id=self.device,
            )
            if self.is_master:
                self.log(f"Distributed evaluation enabled with {self.tot_gpus} GPUs.")
                self.log(f"  - Process group initialized successfully")
                self.log(f"  - Communication backend: NCCL")
                self.log(f"  - NCCL timeout: {nccl_timeout}")
                self.log(f"  - Master process (rank 0) on device: {self.device}")

        amp_cfg = cfg.get("amp", {})
        self.use_amp = amp_cfg.get("enabled", False)  # Enable by default
        self.amp_dtype = torch.bfloat16 if amp_cfg.get("dtype", "bfloat16") == "bfloat16" else torch.float16
        if self.is_master:
            self.log(f"[AMP] Mixed precision: {self.use_amp}, dtype: {self.amp_dtype}")

        self.log(f"Environment setup done.\n")

    def eval(self):
        self.make_datasets()
        self.make_model()

        self.log_buffer = []

        if self.render_size is not None:
            self.log(f"Higher-resolution eval: native Gaussian rendering at "
                     f"{self.render_size}x{self.render_size}")
        self.log("Starting evaluation...")
        self.evaluate_epoch()
        self.log("Evaluation completed.\n")

        if self.need_visualize:
            self.visualize_epoch()
        self.log(", ".join(self.log_buffer))

        if self.enable_tb:
            self.writer.close()

    def make_datasets(self):
        """
        Distributed sampler will extend the dataset with a prefix to make the length divisible by tot_gpus, samplers should be stored in .dist_samplers.
        """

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
                pin_memory=True,
            )
            return loader

        if self.cfg.get("test_dataset") is not None:
            test_dataset = datasets.make(self.cfg["test_dataset"])
            self.log(f"Test dataset: len={len(test_dataset)}")
            l = self.cfg["test_dataset"]["loader"]
            self.test_loader = make_distributed_loader(
                test_dataset,
                l["batch_size"],
                l["num_workers"],
                shuffle=False,
                drop_last=False,
            )

    def make_model(self):
        model = models.make(self.cfg["model"], load_sd=False)
        self.log(f"Model: #params={utils.compute_num_params(model)}")

        checkpoint = torch.load(self.ckpt_path, map_location="cpu")
        self.log("Epoch of the loaded checkpoint: {}".format(checkpoint["epoch"]))
        model.load_state_dict(checkpoint["model"]["sd"])
        self.model = model.cuda()

        if self.distributed:
            self.model = nn.SyncBatchNorm.convert_sync_batchnorm(self.model)
            self.model_ddp = DistributedDataParallel(self.model, device_ids=[self.rank], output_device=self.rank)
            self.log(f"Model wrapped with DistributedDataParallel on GPU {self.rank}\n")
        else:
            self.model_ddp = self.model
            self.log(f"Model running on single GPU (no DDP)\n")

    def log_temp_scalar(self, k, v):
        if self.enable_tb:
            self.writer.add_scalar(k, v)

    def dist_all_reduce_mean_(self, x):
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        x.div_(self.tot_gpus)

    def sync_ave_scalars_(self, ave_scalars):
        for k in ave_scalars.keys():
            x = torch.tensor(ave_scalars[k].item(), dtype=torch.float32, device=self.device)
            self.dist_all_reduce_mean_(x)
            ave_scalars[k].v = x.item()
            ave_scalars[k].n *= self.tot_gpus

    @torch.no_grad()
    def evaluate_step(self, data):
        data = {k: v.cuda() for k, v in data.items()}
        gt = data.pop("gt")

        with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype):
            gaussian_model, params = self.model_ddp(data)

        params_fp32 = {k: v.float() for k, v in params.items()}

        native_H, native_W = gaussian_model.H, gaussian_model.W
        target_H = self.render_size if self.render_size is not None else native_H
        target_W = self.render_size if self.render_size is not None else native_W

        render_H = target_H if target_H != native_H else None
        render_W = target_W if target_W != native_W else None
        pred_dict = gaussian_model(params=params_fp32,
                                   render_H=render_H, render_W=render_W)
        pred = pred_dict["render"].clamp(0, 1)

        B, C, H, W = pred.shape
        T = gt.shape[2]
        pred = pred.view(B // T, T, C, H, W)

        gt = einops.rearrange(gt, "b c t h w -> b t c h w")
        if gt.shape[-2] != H or gt.shape[-1] != W:
            BT_gt = gt.shape[0] * gt.shape[1]
            gt = F.interpolate(gt.reshape(BT_gt, C, gt.shape[-2], gt.shape[-1]),
                               size=(H, W), mode='bicubic', align_corners=False).clamp(0, 1)
            gt = gt.view(pred.shape[0], T, C, H, W)

        pred = einops.rearrange(pred, "b t c h w -> b t h w c")
        gt = einops.rearrange(gt, "b t c h w -> b t h w c")

        mses = ((pred - gt) ** 2).reshape(pred.shape[0], -1).mean(dim=-1)
        psnr = (-10 * torch.log10(mses)).mean()
        pred_4d = pred.flatten(0, 1).permute(0, 3, 1, 2).contiguous()
        gt_4d = gt.flatten(0, 1).permute(0, 3, 1, 2).contiguous()
        ssim_v = ssim(pred_4d, gt_4d, data_range=1, size_average=True)

        return {"psnr": psnr.item(), "ssim": ssim_v.item()}

    def evaluate_epoch(self):
        self.model_ddp.eval()
        ave_scalars = dict()

        pbar = self.test_loader
        if self.is_master:
            pbar = tqdm(pbar, desc="eval", leave=False)

        for data in pbar:
            ret = self.evaluate_step(data)

            B = len(next(iter(data.values())))
            for k, v in ret.items():
                if ave_scalars.get(k) is None:
                    ave_scalars[k] = utils.Averager()
                ave_scalars[k].add(v, n=B)

        if self.distributed:
            # Synchronize before all_reduce to ensure all processes finished their iterations
            dist.barrier()
            self.sync_ave_scalars_(ave_scalars)

        logtext = "Eval Results:"
        for k, v in ave_scalars.items():
            logtext += f" {k}={v.item():.4f}"
            self.log_temp_scalar("test/" + k, v.item())
        self.log_buffer.append(logtext)

    def _gen_vis_result(self, tag, vislist):
        pred_value_range = (0, 1)
        self.model_ddp.eval()
        res = []

        for data in vislist:
            data = {k: v.unsqueeze(0).cuda() if k != "label" else v for k, v in data.items()}
            gt = data.pop("gt")[0]

            with torch.no_grad():
                gaussian_model, params = self.model_ddp(data)
                pred_dict = gaussian_model(params=params)
                pred = pred_dict["render"]  # Shape: (B*T, C, H, W) # B=1, T=T
                # Interpolate from 64x64 to 256x256
                pred = F.interpolate(pred, size=(256, 256), mode="bilinear", align_corners=False)
                pred = einops.rearrange(pred.clamp(*pred_value_range), "t c h w -> c t h w")
            rand_num = random.randrange(gt.shape[1])
            res.append(gt[:, rand_num, :, :])
            res.append(pred[:, rand_num, :, :])

        res = torch.stack(res)
        res = res.detach().cpu()
        imggrid = torchvision.utils.make_grid(res, normalize=True, value_range=pred_value_range)

        if self.enable_tb:
            self.writer.add_image(tag, imggrid)

    def visualize_epoch(self):
        def get_vislist(dataset, n_vis=32):
            ids = torch.arange(n_vis) * (len(dataset) // n_vis)
            return [dataset[i] for i in ids]

        vislist_test = get_vislist(self.test_loader.dataset)
        self._gen_vis_result("vis_test_dataset", vislist_test)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg")
    parser.add_argument("--checkpoint_path", default="save")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--port-offset", "-p", type=int, default=0)
    parser.add_argument("--override_cfg", default=None, help="Path to a YAML file to override config values")
    parser.add_argument("--render_size", type=int, default=None,
                        help="Render Gaussians natively at this resolution instead of training resolution. "
                             "When set, GT is also resized to this resolution for comparison.")
    args = parser.parse_args()
    return args


def recursive_update(base_dict, override_dict):
    """
    Recursively update base_dict with override_dict.
    For nested dicts, it will update iteratively instead of replacing the entire dict.
    """
    for key, value in override_dict.items():
        if key in base_dict and isinstance(base_dict[key], dict) and isinstance(value, dict):
            recursive_update(base_dict[key], value)
        else:
            base_dict[key] = value
    return base_dict


def main_worker(rank, cfg):
    # Enable memory-efficient attention backends BEFORE creating evaluator
    # This is critical for AMP evaluation to avoid OOM issues
    # Flash attention is prioritized as it's more memory efficient
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    if rank == 0:  # Only log once
        print(f"[Rank {rank}] Enabled Flash Attention and Memory-Efficient SDP backends")

    # Pre-compile gsplat extensions in each worker process to ensure compatibility
    # This handles cases where the main process compilation doesn't work in workers
    if "gaussian" in cfg.get("trainer", "").lower():
        try:
            # Import gsplat modules to trigger compilation in this worker process
            import gsplat.cuda as _C

            print(f"[Rank {rank}] gsplat CUDA extensions compiled successfully.")
        except Exception as e:
            print(f"[Rank {rank}] Warning: Failed to load gsplat extensions: {e}")
            # Continue anyway - the error will be caught later if it's critical

    evaluator = Evaluator(rank, cfg)
    evaluator.eval()

    # Cleanup distributed process group to avoid resource leak warning
    if evaluator.distributed:
        dist.destroy_process_group()


def main():
    args = parse_args()
    with open(args.cfg, "r") as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)

    # Apply override config if provided
    if args.override_cfg is not None:
        with open(args.override_cfg, "r") as f:
            override_cfg = yaml.load(f, Loader=yaml.FullLoader)
        cfg = recursive_update(cfg, override_cfg)

    cfg["env"] = dict(
        ckpt_path=args.checkpoint_path,
        tot_gpus=torch.cuda.device_count(),
        port=os.environ.get("MASTER_PORT", str(29600 + args.port_offset)),
        visualize=args.visualize,
        render_size=args.render_size,
    )
    # Log GPU detection for debugging
    print(f"[Main] Detected {cfg['env']} GPU(s)")

    if cfg["env"]["tot_gpus"] > 1:
        mp.spawn(main_worker, args=(cfg,), nprocs=cfg["env"]["tot_gpus"])
    else:
        main_worker(0, cfg)


if __name__ == "__main__":
    main()
