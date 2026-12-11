#!/usr/bin/env python3
"""
Evaluate a checkpoint on a test video, a folder of frame images, or a dataset.

Usage (single video file):
    python eval_video.py \
        --checkpoint path/to/checkpoint.pth \
        --video path/to/video.mp4 \
        --num_frames 8 \
        --output_dir ./eval_outputs

Usage (single frame folder, e.g. UVG):
    python eval_video.py \
        --checkpoint path/to/checkpoint.pth \
        --video path/to/UVG/Beauty_1920x1080_120fps/ \
        --num_frames 8 \
        --output_dir ./eval_outputs

Usage (all videos in a directory, e.g. all UVG):
    python eval_video.py \
        --checkpoint path/to/checkpoint.pth \
        --video_dir path/to/UVG/ \
        --num_frames 8 \
        --output_dir ./eval_outputs

Usage (K400 dataset):
    python eval_video.py \
        --checkpoint path/to/checkpoint.pth \
        --dataset k400 \
        --output_dir ./eval_outputs

Usage (high-resolution encoding):
    python eval_video.py \
        --checkpoint path/to/checkpoint.pth \
        --video path/to/video.mp4 \
        --encode_size 512 \
        --output_dir ./eval_outputs

Usage (DAVIS dataset):
    python eval_video.py \
        --checkpoint path/to/checkpoint.pth \
        --dataset davis \
        --output_dir ./eval_outputs

Usage (DAVIS at higher resolution):
    python eval_video.py \
        --checkpoint path/to/checkpoint.pth \
        --dataset davis \
        --render_size 1280x720 \
        --output_dir ./eval_outputs

Modes:
  --video     Evaluate on a single video file or frame folder.
  --video_dir Evaluate on all sub-folders (each = one video) under a directory.
  --dataset   Evaluate on a full dataset (k400, ssv2, ucf101, davis, or uvg).
"""

import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from decord import VideoReader, cpu
import imageio
import einops

import models
import datasets.video_transforms as video_transforms
import datasets.volume_transforms as volume_transforms
from refine_utils import refine_gaussians


def _prepare_encoder_from_gt(gt, encode_H, encode_W):
    """Build encoder input (B, C, T, encode_H, encode_W) from GT (B, C, T, H, W)."""
    B, C, T, H, W = gt.shape
    if H == encode_H and W == encode_W:
        return gt

    gt_flat = gt.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
    inp_flat = F.interpolate(
        gt_flat, size=(encode_H, encode_W),
        mode='bilinear', align_corners=False)
    return inp_flat.reshape(B, T, C, encode_H, encode_W).permute(0, 2, 1, 3, 4)


def _prepare_encoder_from_gt_cthw(gt_cthw, encode_H, encode_W):
    """Build encoder tensor (C, T, encode_H, encode_W) from one clip (C, T, H, W)."""
    return _prepare_encoder_from_gt(
        gt_cthw.unsqueeze(0), encode_H, encode_W).squeeze(0)


def _output_video_fps(args):
    """Playback FPS for saved MP4s (match subsampled frame cadence)."""
    subsample = max(1, int(getattr(args, 'subsample', 1) or 1))
    source = getattr(args, 'source_fps', None)
    if source is not None and source > 0:
        return max(1, int(round(float(source) / subsample)))
    return int(getattr(args, 'fps', 4))


def _hypernet_data_dict(inp, pe_scale):
    return {'inp': inp, 'pe_scale': pe_scale}


def _render_from_params(gaussian_model, params, render_H, render_W):
    """Natively rasterize Gaussians at (render_H, render_W)."""
    params_fp32 = {k: v.float() for k, v in params.items()}
    pred_dict = gaussian_model(
        params=params_fp32, render_H=render_H, render_W=render_W)
    return pred_dict['render'].clamp(0, 1)


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate checkpoint on a test video or K400 dataset')
    parser.add_argument('--checkpoint', '-c', type=str, required=True,
                        help='Path to the checkpoint file (.pth)')

    # Single-video mode
    parser.add_argument('--video', '-v', type=str, default=None,
                        help='Path to a video file or a directory of frame images')
    parser.add_argument('--video_dir', type=str, default=None,
                        help='Path to a directory of video folders (each subfolder = one video of frames). '
                             'Evaluates all videos and reports per-video + aggregate metrics.')
    parser.add_argument('--num_frames', '-n', type=int, default=None,
                        help='Number of frames to use. For single video mode defaults to 8. '
                             'For --video_dir mode defaults to all (after subsampling).')
    parser.add_argument('--subsample', type=int, default=1,
                        help='Frame subsampling factor. E.g. --subsample 4 takes every 4th frame '
                             'from the source (120fps UVG -> 30fps). Default: 1 (no subsampling).')
    parser.add_argument('--eval_batch_size', type=int, default=4,
                        help='Number of T-frame chunks to batch together for --video_dir mode '
                             '(default: 4). Reduce if OOM.')
    parser.add_argument('--source_fps', type=float, default=None,
                        help='Native capture FPS before --subsample (e.g. 120 for '
                             'UVG PNG sequences). Saved MP4 FPS = source_fps/subsample '
                             'when set; otherwise --fps is used.')
    parser.add_argument('--fps', type=int, default=4,
                        help='FPS for saved MP4 when --source_fps is not set (default: 4)')
    parser.add_argument('--save_frames', action='store_true',
                        help='Save individual frames as images')
    parser.add_argument('--save_videos', action='store_true',
                        help='Save GT/pred MP4 videos for each sample (works with --dataset k400)')
    parser.add_argument('--side_by_side', action='store_true', default=False,
                        help='Create side-by-side comparison video (default: True)')

    # Dataset evaluation mode
    parser.add_argument('--dataset', type=str, default=None,
                        choices=['k400', 'ucf101', 'ssv2', 'davis', 'uvg'],
                        help='Evaluate on a dataset instead of a single video')
    parser.add_argument('--data_path', type=str, default=None,
                        help='Root directory for dataset videos / frame folders '
                             '(overrides directory paths in the annotation CSV for davis/uvg, '
                             'or provides the prefix for relative paths in ucf101/ssv2)')
    parser.add_argument('--anno_path', type=str, default=None,
                        help='Annotation CSV path for dataset evaluation. '
                             'Defaults to the split CSV under datasets/annotations/<dataset>/. '
                             'Pass "none" to evaluate all entries in --data_path (ucf101/davis/uvg).')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for dataset evaluation (default: 32)')
    parser.add_argument('--num_workers', type=int, default=8,
                        help='DataLoader workers for dataset evaluation (default: 8)')
    parser.add_argument('--max_videos', type=int, default=None,
                        help='Limit number of videos to evaluate (default: all)')

    # Shared options
    parser.add_argument('--output_dir', '-o', type=str, default='./eval_outputs',
                        help='Directory to save output (default: ./eval_outputs)')
    parser.add_argument('--resize', type=int, default=256,
                        help='Resize frames to this size for encoder input (default: 256)')
    parser.add_argument('--encode_size', type=str, default=None,
                        help='Feed frames to the encoder at this resolution (e.g. "512" for square, '
                             '"640x480" for WxH). When larger than --resize (training resolution), '
                             'positional embeddings are interpolated and RoPE uses Position Interpolation. '
                             'Defaults to --resize value.')
    parser.add_argument('--pe_scale', type=float, default=1.0,
                        help='Scale factor for absolute positional embeddings in the tokenizer. '
                             'Try 0.0 to disable (rely on RoPE only) or <1.0 to attenuate when '
                             'encoding at non-training resolutions. Default: 1.0.')
    parser.add_argument('--render_size', type=str, default=None,
                        help='Render Gaussians natively at this resolution (e.g. "512" for square, '
                             '"1280x720" for WxH). Defaults to --encode_size (or --resize).')
    parser.add_argument('--refine', action='store_true',
                        help='Test-time refinement: optimize the predicted Gaussian parameters '
                             'via gradient descent at the target render resolution.')
    parser.add_argument('--refine_steps', type=int, default=200,
                        help='Number of optimization steps for --refine (default: 200).')
    parser.add_argument('--refine_lr', type=float, default=1e-5,
                        help='Learning rate for --refine (default: 1e-5). '
                             'Use small values (1e-6 to 1e-4) to fine-tune from '
                             'the hypernetwork initialization without diverging.')
    parser.add_argument('--densify', action='store_true',
                        help='Enable Gaussian densification during --refine. Adds new Gaussians '
                             'in under-reconstructed regions via clone/split.')
    parser.add_argument('--densify_interval', type=int, default=50,
                        help='Densify every N steps during refinement (default: 50).')
    parser.add_argument('--densify_until', type=int, default=150,
                        help='Stop densifying after this step (default: 150).')
    parser.add_argument('--patch_grid', type=str, default=None,
                        help='Enable patch-based evaluation. Format: "COLSxROWS" (e.g. "2x3"). '
                             'The render_size frame is split into COLS*ROWS non-overlapping patches, '
                             'each patch is downscaled to encode_size, encoded, and rendered back '
                             'at the original patch size. Patches are reassembled for comparison.')
    parser.add_argument('--patch_overlap', type=int, default=0,
                        help='Overlap in pixels (render-space) on each side of every patch. '
                             'Each patch is extracted with this extra margin, rendered at the '
                             'extended size, then cropped back to the nominal region. '
                             'Eliminates visible seams at patch borders. Try 32-64. Default: 0.')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to run inference on (default: cuda)')
    # Perceptual and temporal metrics
    parser.add_argument('--lpips', action='store_true',
                        help='Compute per-frame spatial LPIPS (AlexNet) and report '
                             'the dataset mean alongside PSNR/SSIM.')
    parser.add_argument('--rfid', action='store_true',
                        help='Compute reconstruction FID (rFID) on Inception-V3 features '
                             'over all frames (requires `pytorch-fid`).')
    parser.add_argument('--temporal_metrics', action='store_true',
                        help='Compute temporal-consistency metrics (Δ-PSNR, TCE, tLP) '
                             'over consecutive frame pairs and record them in JSON output.')
    parser.add_argument('--results_json', type=str, default=None,
                        help='If set, write all aggregated dataset metrics to this JSON '
                             'path in addition to the human-readable .txt summary.')
    return parser.parse_args()


def load_checkpoint(checkpoint_path, device='cuda'):
    """Load model from checkpoint."""
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Extract model spec and load weights
    model_spec = checkpoint['model']
    model = models.make(model_spec, load_sd=True)
    model = model.to(device)
    model.eval()
    
    # Extract config info
    cfg = checkpoint.get('cfg', {})
    epoch = checkpoint.get('epoch', 'unknown')
    
    print(f"  Model: {model_spec['name']}")
    print(f"  Epoch: {epoch}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    return model, cfg


def _sample_indices(total_frames, num_frames):
    """Return uniformly-spaced frame indices, repeating if necessary."""
    if total_frames < num_frames:
        indices = list(range(total_frames))
        while len(indices) < num_frames:
            indices.extend(list(range(total_frames)))
        return indices[:num_frames]
    sample_rate = max(1, total_frames // num_frames)
    indices = [x for x in range(0, total_frames, sample_rate)][:num_frames]
    while len(indices) < num_frames:
        indices.append(indices[-1])
    return indices[:num_frames]


def _load_frames_from_dir(frame_dir, num_frames):
    """Load frames from a directory of images (sorted by filename)."""
    IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
    all_files = sorted([
        f for f in os.listdir(frame_dir)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTS
    ])
    if not all_files:
        raise FileNotFoundError(f"No image files found in: {frame_dir}")

    total_frames = len(all_files)
    print(f"  Total frames in directory: {total_frames}")
    indices = _sample_indices(total_frames, num_frames)
    print(f"  Sampled frame indices: {indices}")

    frames_list = []
    for idx in indices:
        img = Image.open(os.path.join(frame_dir, all_files[idx])).convert('RGB')
        frames_list.append(np.array(img))
    return frames_list


def _load_frames_from_video(video_path, num_frames):
    """Load frames from a video file using decord."""
    vr = VideoReader(video_path, num_threads=1, ctx=cpu(0))
    total_frames = len(vr)
    print(f"  Total frames in video: {total_frames}")
    indices = _sample_indices(total_frames, num_frames)
    print(f"  Sampled frame indices: {indices}")

    vr.seek(0)
    frames = vr.get_batch(indices).asnumpy()  # (T, H, W, C)
    return [frames[i] for i in range(frames.shape[0])]


def load_video_frames(video_path, num_frames, resize=256, crop_size=None,
                      direct_resize=None):
    """Load and preprocess video frames from a video file or frame directory.
    
    Args:
        video_path: Path to a video file or a directory of frame images.
        num_frames: Number of frames to sample.
        resize: Resize shorter side to this value.
        crop_size: (H, W) tuple for center crop. If None, uses (resize, resize).
        direct_resize: (H, W) tuple — if provided, directly resize each frame
            to this exact size (no shorter-side resize, no crop).
    """
    print(f"Loading video: {video_path}")
    
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Path not found: {video_path}")
    
    if os.path.isdir(video_path):
        frames_list = _load_frames_from_dir(video_path, num_frames)
    else:
        frames_list = _load_frames_from_video(video_path, num_frames)
    
    tensor_frames = transform_frames(frames_list, resize, crop_size=crop_size,
                                     direct_resize=direct_resize)
    
    print(f"  Output tensor shape: {tensor_frames.shape}")
    
    return tensor_frames, frames_list


def load_raw_frames(path, subsample=1, max_frames=None):
    """Load raw frames (numpy arrays) with optional subsampling.

    Args:
        path: Video file or directory of frame images.
        subsample: Take every Nth frame (1 = no subsampling).
        max_frames: Cap total frames after subsampling (None = all).

    Returns:
        List of numpy arrays (H, W, C) uint8.
    """
    IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}

    if os.path.isdir(path):
        all_files = sorted([
            f for f in os.listdir(path)
            if os.path.splitext(f)[1].lower() in IMAGE_EXTS
        ])
        if not all_files:
            raise FileNotFoundError(f"No image files found in: {path}")
        indices = list(range(0, len(all_files), subsample))
        if max_frames is not None:
            indices = indices[:max_frames]
        frames = []
        for idx in indices:
            img = Image.open(os.path.join(path, all_files[idx])).convert('RGB')
            frames.append(np.array(img))
        return frames
    else:
        vr = VideoReader(path, num_threads=1, ctx=cpu(0))
        total = len(vr)
        indices = list(range(0, total, subsample))
        if max_frames is not None:
            indices = indices[:max_frames]
        vr.seek(0)
        batch = vr.get_batch(indices).asnumpy()
        return [batch[i] for i in range(batch.shape[0])]


def transform_frames(frames_list, resize, crop_size=None, direct_resize=None):
    """Apply resize + center-crop + to-tensor on a list of numpy frames.

    Args:
        frames_list: List of (H, W, C) numpy arrays or PIL Images.
        resize: Resize shorter side to this value (used when direct_resize is None).
        crop_size: (H, W) for center crop. If None, uses (resize, resize).
        direct_resize: (H, W) tuple — if provided, directly resize each frame
            to this exact size (no shorter-side resize, no crop). Preserves
            the full spatial extent of the original frame.

    Returns:
        Tensor of shape (C, T, H, W).
    """
    if direct_resize is not None:
        tgt_h, tgt_w = direct_resize
        resized = []
        for fr in frames_list:
            img = Image.fromarray(fr).resize((tgt_w, tgt_h), Image.BILINEAR)
            resized.append(np.array(img))
        transform = volume_transforms.ClipToTensor()
        return transform(resized)

    # Convert numpy arrays to PIL images so that video_transforms.Resize uses
    # PIL BILINEAR (matching torchvision.transforms.Resize used during training)
    # rather than cv2.INTER_LINEAR which lacks anti-aliasing on downscale.
    pil_frames = [Image.fromarray(fr) if isinstance(fr, np.ndarray) else fr
                  for fr in frames_list]

    if crop_size is None:
        crop_size = (resize, resize)
    transform = video_transforms.Compose([
        video_transforms.Resize(resize, interpolation='bilinear'),
        video_transforms.CenterCrop(size=crop_size),
        volume_transforms.ClipToTensor(),
    ])
    return transform(pil_frames)


def split_into_patches(tensor, grid_rows, grid_cols):
    """Split a (C, T, H, W) tensor into a grid of non-overlapping patches.

    Returns:
        list of (C, T, patch_H, patch_W) tensors in row-major order,
        plus (patch_H, patch_W).
    """
    C, T, H, W = tensor.shape
    patch_H = H // grid_rows
    patch_W = W // grid_cols
    patches = []
    for r in range(grid_rows):
        for c in range(grid_cols):
            y = r * patch_H
            x = c * patch_W
            patches.append(tensor[:, :, y:y + patch_H, x:x + patch_W])
    return patches, (patch_H, patch_W)


def reassemble_patches(patches, grid_rows, grid_cols, T):
    """Reassemble a list of (T, C, pH, pW) patch tensors into a full frame.

    Returns:
        (T, C, H, W) tensor.
    """
    rows = []
    idx = 0
    for r in range(grid_rows):
        row_patches = []
        for c in range(grid_cols):
            row_patches.append(patches[idx])
            idx += 1
        rows.append(torch.cat(row_patches, dim=-1))   # cat along W
    return torch.cat(rows, dim=-2)                      # cat along H


def _batched_refine(model, input_batch, args, gt_list,
                    render_H=None, render_W=None, pe_scale=1.0):
    """Run hypernetwork + per-clip refinement, return (B, T, C, H, W) predictions."""
    device = args.device
    results = []
    for i in range(input_batch.shape[0]):
        x = input_batch[i:i+1].to(device)
        with torch.no_grad():
            data = _hypernet_data_dict(x, pe_scale)
            gaussian_model, params = model(data)
        params_fp32 = {k: v.float() for k, v in params.items()}

        gt_i = gt_list[i]  # (C, T, H, W)
        T = gt_i.shape[1]
        gt_flat = gt_i.permute(1, 0, 2, 3).to(device)  # (T, C, H, W)

        with torch.enable_grad():
            refined = refine_gaussians(
                gaussian_model, params_fp32, gt_flat,
                render_H=render_H, render_W=render_W,
                num_steps=args.refine_steps, lr=args.refine_lr,
                densify=args.densify,
                densify_interval=args.densify_interval,
                densify_until=args.densify_until)

        with torch.no_grad():
            pred = _render_from_params(
                gaussian_model, refined, render_H, render_W)
        _, C, oH, oW = pred.shape
        results.append(pred.view(1, T, C, oH, oW).cpu())

    return torch.cat(results, dim=0)


def _single_video_refine(model, encoder_tensor, gt_tensor, args,
                          render_H=None, render_W=None):
    """Run hypernetwork + refinement for a single video (used by main())."""
    device = args.device
    pe_scale = getattr(args, 'pe_scale', 1.0)
    x = encoder_tensor.unsqueeze(0).to(device)
    data = _hypernet_data_dict(x, pe_scale)
    with torch.no_grad():
        gaussian_model, params = model(data)
    params_fp32 = {k: v.float() for k, v in params.items()}

    gt_flat = gt_tensor.permute(1, 0, 2, 3).to(device)  # (T, C, H, W)

    refined = refine_gaussians(
        gaussian_model, params_fp32, gt_flat,
        render_H=render_H, render_W=render_W,
        num_steps=args.refine_steps, lr=args.refine_lr,
        densify=args.densify,
        densify_interval=args.densify_interval,
        densify_until=args.densify_until)

    with torch.no_grad():
        return _render_from_params(
            gaussian_model, refined, render_H, render_W).cpu()


@torch.no_grad()
def run_inference(model, input_tensor, device='cuda', render_H=None, render_W=None,
                  pe_scale=1.0):
    """Run model inference on input frames and natively rasterize Gaussians.
    
    Args:
        model: Trained hypernetwork model.
        input_tensor: (C, T, H, W) tensor at encoder resolution.
        device: Device for inference.
        render_H: Override render height (for higher-resolution rendering). None = model default.
        render_W: Override render width (for higher-resolution rendering). None = model default.
        pe_scale: Scale factor for absolute positional embeddings (0.0 = RoPE only).
    """
    x = input_tensor.unsqueeze(0).to(device)
    data = _hypernet_data_dict(x, pe_scale)
    gaussian_model, params = model(data)
    pred = _render_from_params(gaussian_model, params, render_H, render_W)
    
    # Get dimensions
    B, C, T, _, _ = x.shape
    _, C_out, out_H, out_W = pred.shape
    
    if render_H is None and render_W is None:
        if pred.shape[-2] != x.shape[-2] or pred.shape[-1] != x.shape[-1]:
            raise RuntimeError(
                f"Prediction spatial size {pred.shape[-2:]} does not match "
                f"input size {x.shape[-2:]}. Pass --render_size explicitly.")
    
    # Reshape to (B, T, C, out_H, out_W)
    pred = pred.view(B, T, C_out, out_H, out_W)
    
    # Handle different output shapes
    if pred.dim() == 5:
        # (B, T, C, H, W) -> squeeze batch
        pred = pred.squeeze(0)  # (T, C, H, W)
    
    return pred.cpu()


@torch.no_grad()
def run_inference_batched(model, input_batch, device='cuda',
                          render_H=None, render_W=None, pe_scale=1.0):
    """Run model inference on a batch of T-frame clips and natively rasterize.

    Args:
        model: Trained hypernetwork model.
        input_batch: (B, C, T, H, W) tensor at encoder resolution.
        device: Device for inference.
        render_H/render_W: Optional render resolution override.
        pe_scale: Scale factor for absolute positional embeddings.

    Returns:
        (B, T, C, out_H, out_W) tensor of predictions.
    """
    x = input_batch.to(device)
    B, C, T, _, _ = x.shape

    data = _hypernet_data_dict(x, pe_scale)
    gaussian_model, params = model(data)

    pred = _render_from_params(gaussian_model, params, render_H, render_W)

    _, C_out, out_H, out_W = pred.shape

    if render_H is None and render_W is None:
        if pred.shape[-2] != x.shape[-2] or pred.shape[-1] != x.shape[-1]:
            raise RuntimeError(
                f"Prediction spatial size {pred.shape[-2:]} does not match "
                f"input size {x.shape[-2:]}. Pass --render_size explicitly.")

    return pred.view(B, T, C_out, out_H, out_W).cpu()


def tensor_to_frames(tensor):
    """Convert tensor (T, C, H, W) or (C, T, H, W) to list of numpy frames (H, W, C)."""
    if tensor.dim() == 4:
        if tensor.shape[0] == 3:  # (C, T, H, W)
            tensor = tensor.permute(1, 0, 2, 3)  # -> (T, C, H, W)
    
    frames = []
    for t in range(tensor.shape[0]):
        frame = tensor[t].permute(1, 2, 0).numpy()  # (C, H, W) -> (H, W, C)
        frame = (frame * 255).clip(0, 255).astype(np.uint8)
        frames.append(frame)
    return frames


def create_comparison_video(gt_frames, pred_frames, output_path, fps=4):
    """Create side-by-side comparison video."""
    print(f"Creating comparison video: {output_path}")
    
    comparison_frames = []
    for gt, pred in zip(gt_frames, pred_frames):
        # Ensure both have same size
        if gt.shape != pred.shape:
            # Resize pred to match gt
            pred_pil = Image.fromarray(pred).resize((gt.shape[1], gt.shape[0]), Image.BILINEAR)
            pred = np.array(pred_pil)
        
        # Create side-by-side with divider
        divider_width = 4
        divider = np.ones((gt.shape[0], divider_width, 3), dtype=np.uint8) * 128
        
        combined = np.concatenate([gt, divider, pred], axis=1)
        comparison_frames.append(combined)
    
    # Write video
    imageio.mimwrite(output_path, comparison_frames, fps=fps, quality=8)
    print(f"  Saved video with {len(comparison_frames)} frames at {fps} FPS")


def create_stacked_video(gt_frames, pred_frames, output_path, fps=4):
    """Create vertically stacked comparison video (GT on top, Pred on bottom)."""
    print(f"Creating stacked video: {output_path}")
    
    stacked_frames = []
    for gt, pred in zip(gt_frames, pred_frames):
        if gt.shape != pred.shape:
            pred_pil = Image.fromarray(pred).resize((gt.shape[1], gt.shape[0]), Image.BILINEAR)
            pred = np.array(pred_pil)
        
        # Create vertical stack with divider
        divider_height = 4
        divider = np.ones((divider_height, gt.shape[1], 3), dtype=np.uint8) * 128
        
        stacked = np.concatenate([gt, divider, pred], axis=0)
        stacked_frames.append(stacked)
    
    imageio.mimwrite(output_path, stacked_frames, fps=fps, quality=8)
    print(f"  Saved video with {len(stacked_frames)} frames at {fps} FPS")


def save_individual_frames(gt_frames, pred_frames, output_dir):
    """Save individual ground truth and predicted frames."""
    gt_dir = os.path.join(output_dir, 'gt_frames')
    pred_dir = os.path.join(output_dir, 'pred_frames')
    os.makedirs(gt_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)
    
    for i, (gt, pred) in enumerate(zip(gt_frames, pred_frames)):
        gt_path = os.path.join(gt_dir, f'frame_{i:04d}.png')
        pred_path = os.path.join(pred_dir, f'frame_{i:04d}.png')
        
        Image.fromarray(gt).save(gt_path)
        Image.fromarray(pred).save(pred_path)
    
    print(f"  Saved {len(gt_frames)} GT frames to {gt_dir}")
    print(f"  Saved {len(pred_frames)} pred frames to {pred_dir}")


def compute_metrics(gt_tensor, pred_tensor):
    """Compute PSNR and MSE between ground truth and predictions."""
    # Ensure same shape
    if gt_tensor.shape != pred_tensor.shape:
        pred_tensor = F.interpolate(
            pred_tensor.unsqueeze(0), 
            size=gt_tensor.shape[-2:], 
            mode='bilinear', 
            align_corners=False
        ).squeeze(0)
    
    # Compute per-frame MSE: gt/pred are (C, T, H, W)
    mse_per_frame = ((gt_tensor - pred_tensor) ** 2).mean(dim=(0, 2, 3))  # (T,)
    mse = mse_per_frame.mean().item()
    psnr_per_frame = -10 * torch.log10(mse_per_frame.clamp(min=1e-10))
    psnr = psnr_per_frame.mean().item()
    
    return {
        'mse': mse,
        'psnr': psnr,
        'psnr_per_frame': psnr_per_frame.numpy().tolist(),
    }


# ---------------------------------------------------------------------------
# Module-level LPIPS singleton — instantiating ``lpips.LPIPS`` is ~100ms +
# allocates an AlexNet on the device.  We previously created one inside
# ``compute_temporal_metrics`` per call which made aggregating tLP across a
# dataset O(N_clips) AlexNet allocations.  Use this getter instead.
# ---------------------------------------------------------------------------
_LPIPS_CACHE = {}


def _get_lpips_fn(device='cpu'):
    """Return a cached eval-mode AlexNet LPIPS module on ``device``.

    Returns None if the ``lpips`` package is not importable. The same
    instance is reused across calls; switching device creates a second
    cached instance for that device.
    """
    key = str(device)
    if key in _LPIPS_CACHE:
        return _LPIPS_CACHE[key]
    try:
        import lpips as _lpips
        fn = _lpips.LPIPS(net='alex', verbose=False).to(device).eval()
        for p in fn.parameters():
            p.requires_grad_(False)
        _LPIPS_CACHE[key] = fn
        return fn
    except Exception:
        _LPIPS_CACHE[key] = None
        return None


def compute_temporal_metrics(gt_tensor, pred_tensor, lpips_fn=None,
                             device=None, return_per_pair=False):
    """Compute per-clip temporal-consistency metrics on a (C, T, H, W) pair.

    All inputs are float tensors in [0, 1] of shape (C, T, H, W). The clip
    must have T >= 2 frames or only spatial-variability metrics are produced.

    Returns a dict with the following keys (whenever T >= 2):

      - ``delta_mse_sum`` (float): sum over the (T-1) consecutive-frame pairs
        of ``mean_{c,h,w}((Δ_GT - Δ_pred)^2)``. Aggregator-friendly: divide
        by ``n_pairs`` (also returned) to get the mean MSE; do *not* aggregate
        ``delta_psnr_db`` directly across clips because PSNR averages
        non-linearly. The renderer-difference signal lives in [-1, 1] (range
        2.0), so ``delta_psnr_db = 10*log10(4 / mean_MSE)``.
      - ``delta_psnr_db`` (float): per-clip dB. Range-aware: MAX^2 = 4 (the
        signal lives in [-1, 1]). Computed as
        ``10*log10(4 / mean(per_pair_MSE))``, i.e. averaging in MSE space
        before converting to dB. Comparable across clips of equal length.
        Higher = better temporal fidelity.
      - ``tce_num_sum`` / ``tce_den_sum`` (float): aggregator-friendly per-pair
        sums of the TCE numerator (Δ-error MSE) and denominator (Δ-GT MSE).
        Per-clip TCE = ``tce_num_sum / max(tce_den_sum, eps)``.
      - ``tce`` (float): per-clip "Temporal Consistency Error" =
        ``Σ_t ‖Δ_GT_t - Δ_pred_t‖^2 / Σ_t ‖Δ_GT_t‖^2``. Dimensionless ratio,
        lower = better motion preservation.
      - ``tlp_sum`` (float, only if LPIPS available): sum of per-pair LPIPS
        between Δ_GT and Δ_pred. Aggregator-friendly. None if LPIPS unavailable.
      - ``tLP`` (float or None): mean per-pair LPIPS for this clip.
        Convention follows FastNeRV / D2GV: LPIPS(AlexNet) on consecutive-
        frame *differences*, both in [-1, 1] (the natural range of the
        difference signal). Lower = better temporal perceptual fidelity.
      - ``n_pairs`` (int): number of consecutive frame pairs = T - 1.

    Always returned (even for T == 1):
      - ``psnr_std`` (float): std of per-frame PSNR (intra-clip variability).
      - ``ssim_per_frame`` (list[float]) / ``ssim_mean`` / ``ssim_std``.

    Notes on correctness:
      * Δ-PSNR previously used MAX = 1 (image range) instead of MAX = 2
        (difference range), under-reporting by ~6.02 dB. Fixed.
      * Δ-PSNR previously averaged dB across pairs which is statistically
        biased; we now average in MSE space and convert once. Fixed.
      * The previous docstring promised a ``warping_error`` key that was
        never produced; removed (genuine warping error needs optical flow).

    Args:
        lpips_fn: optional pre-loaded LPIPS module. If None, uses the
            module-level cache via ``_get_lpips_fn(device)``. Pass an
            already-on-GPU module if you call this in a hot loop.
        device: target device for LPIPS. Defaults to gt_tensor.device.
        return_per_pair: if True, additionally returns per-pair MSE / LPIPS
            lists for plotting.
    """
    from pytorch_msssim import ssim as compute_ssim

    C, T, H, W = gt_tensor.shape
    metrics = {}

    mse_per_frame = ((gt_tensor - pred_tensor) ** 2).mean(dim=(0, 2, 3))
    psnr_per_frame = -10 * torch.log10(mse_per_frame.clamp(min=1e-10))
    metrics['psnr_std'] = psnr_per_frame.std().item()
    metrics['psnr_per_frame'] = psnr_per_frame.detach().cpu().numpy().tolist()

    gt_frames = gt_tensor.permute(1, 0, 2, 3).contiguous()
    pred_frames = pred_tensor.permute(1, 0, 2, 3).contiguous()

    ssim_per_frame = []
    for t in range(T):
        s = compute_ssim(
            pred_frames[t:t+1], gt_frames[t:t+1],
            data_range=1.0, size_average=True,
        ).item()
        ssim_per_frame.append(s)
    metrics['ssim_per_frame'] = ssim_per_frame
    metrics['ssim_mean'] = float(np.mean(ssim_per_frame))
    metrics['ssim_std'] = float(np.std(ssim_per_frame))

    if T < 2:
        metrics['n_pairs'] = 0
        return metrics

    gt_delta = gt_frames[1:] - gt_frames[:-1]
    pred_delta = pred_frames[1:] - pred_frames[:-1]
    n_pairs = gt_delta.shape[0]
    metrics['n_pairs'] = int(n_pairs)

    delta_mse = ((gt_delta - pred_delta) ** 2).mean(dim=(1, 2, 3))
    delta_mse_mean = delta_mse.mean().item()
    metrics['delta_mse_sum'] = float(delta_mse.sum().item())
    metrics['delta_mse_mean'] = float(delta_mse_mean)
    # Range-aware Δ-PSNR: difference signal in [-1, 1] (range = 2 → MAX^2 = 4).
    # Averaging in MSE space then converting once (the right thing).
    metrics['delta_psnr_db'] = float(
        10.0 * np.log10(4.0 / max(delta_mse_mean, 1e-12)))

    gt_delta_energy = (gt_delta ** 2).mean(dim=(1, 2, 3))
    tce_num = float(delta_mse.sum().item())
    tce_den = float(gt_delta_energy.sum().item())
    metrics['tce_num_sum'] = tce_num
    metrics['tce_den_sum'] = tce_den
    metrics['tce'] = float(tce_num / max(tce_den, 1e-12))

    if return_per_pair:
        metrics['delta_mse_per_pair'] = delta_mse.detach().cpu().numpy().tolist()

    if lpips_fn is None:
        if device is None:
            device = gt_tensor.device
        lpips_fn = _get_lpips_fn(device)

    # AlexNet inside LPIPS has 5 max-pool stages of stride 2 → it cannot
    # handle inputs smaller than 32×32 (would produce a 0×0 feature map).
    # Skip tLP gracefully when the input is too small rather than crashing.
    too_small_for_lpips = (H < 32 or W < 32)

    if lpips_fn is None or too_small_for_lpips:
        metrics['tlp_sum'] = None
        metrics['tLP'] = None
        if too_small_for_lpips and lpips_fn is not None:
            metrics['tlp_skipped_reason'] = (
                f'input HxW = {H}x{W} too small for AlexNet (need ≥32×32)')
    else:
        with torch.no_grad():
            lp_device = next(lpips_fn.parameters()).device
            gt_d = gt_delta.to(lp_device, non_blocking=True)
            pr_d = pred_delta.to(lp_device, non_blocking=True)
            if gt_d.shape[1] == 1:
                gt_d = gt_d.repeat(1, 3, 1, 1)
                pr_d = pr_d.repeat(1, 3, 1, 1)
            # LPIPS expects [-1, 1]; the difference signal is already in
            # [-1, 1] (each frame is in [0, 1]) so no rescale needed.
            tlp_vec = lpips_fn(gt_d, pr_d).reshape(-1)
        tlp_sum = float(tlp_vec.sum().item())
        metrics['tlp_sum'] = tlp_sum
        metrics['tLP'] = float(tlp_sum / n_pairs)
        if return_per_pair:
            metrics['tLP_per_pair'] = tlp_vec.detach().cpu().numpy().tolist()

    return metrics


class VideoFolderDataset(torch.utils.data.Dataset):
    """Lightweight dataset that loads videos from a flat directory.

    Each video file is loaded with decord, uniformly sampled to ``num_frames``
    frames, then resize + center-cropped.

    Args:
        root: Directory containing video files.
        anno_path: Optional CSV annotation file. If provided, only videos
            listed in the CSV are used (first column = path or filename,
            second column = label). Paths can be absolute or relative to root.
        crop_h, crop_w: If provided, resize shortest side to
            ``min(crop_h, crop_w)`` and center-crop to ``(crop_h, crop_w)``.
            Defaults to ``(resize, resize)`` square crop.
    """
    VIDEO_EXTS = {'.avi', '.mp4', '.mkv', '.webm', '.mov'}

    def __init__(self, root, num_frames=8, resize=256,
                 crop_h=None, crop_w=None, anno_path=None):
        self.root = root
        self.num_frames = num_frames
        self.crop_h = crop_h or resize
        self.crop_w = crop_w or resize
        self.resize = min(self.crop_h, self.crop_w)

        if anno_path is not None:
            import pandas as pd
            df = pd.read_csv(anno_path, header=None)
            paths = list(df.iloc[:, 0])
            self.files = []
            for p in paths:
                if os.path.isabs(p):
                    self.files.append(p)
                else:
                    self.files.append(os.path.join(root, p))
            self._absolute_paths = True
        else:
            self.files = sorted([
                f for f in os.listdir(root)
                if os.path.splitext(f)[1].lower() in self.VIDEO_EXTS
            ])
            self._absolute_paths = False

        if not self.files:
            raise FileNotFoundError(
                f"No video files found in {root}"
                + (f" (anno_path={anno_path})" if anno_path else ""))

        self.transform = video_transforms.Compose([
            video_transforms.Resize(self.resize, interpolation='bilinear'),
            video_transforms.CenterCrop(size=(self.crop_h, self.crop_w)),
            volume_transforms.ClipToTensor(),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx] if self._absolute_paths else os.path.join(
            self.root, self.files[idx])
        try:
            vr = VideoReader(path, num_threads=1, ctx=cpu(0))
        except Exception:
            print(f"WARNING: cannot load {path}, returning black frames")
            dummy = [np.zeros((self.resize, self.resize, 3), dtype=np.uint8)] * self.num_frames
            video = self.transform(dummy)
            return {'inp': video, 'gt': video}

        total = len(vr)
        clip_len = self.num_frames
        if total < clip_len:
            indices = list(range(total))
            while len(indices) < clip_len:
                indices.extend(list(range(total)))
            indices = indices[:clip_len]
        else:
            rate = max(1, total // clip_len)
            indices = [x for x in range(0, total, rate)][:clip_len]
            while len(indices) < clip_len:
                indices.append(indices[-1])
            indices = indices[:clip_len]

        vr.seek(0)
        buffer = vr.get_batch(indices).asnumpy()
        frames = [buffer[i] for i in range(buffer.shape[0])]
        video = self.transform(frames)
        return {'inp': video, 'gt': video}


@torch.no_grad()
def eval_dataset(model, cfg, args, render_H=None, render_W=None,
                 encode_H=None, encode_W=None):
    """Evaluate model on K400 test set, UCF-101, or SSv2 using a batched DataLoader."""
    from torch.utils.data import DataLoader
    from pytorch_msssim import ssim as compute_ssim
    from tqdm import tqdm
    import datasets as ds_module

    device = args.device
    if encode_H is None:
        encode_H = args.resize
    if encode_W is None:
        encode_W = args.resize

    ds_name = args.dataset  # 'k400', 'ucf101', or 'ssv2'

    superres = (render_H is not None and
                (render_H != args.resize or render_W != args.resize))
    gt_H = render_H if superres else args.resize
    gt_W = render_W if superres else args.resize
    gt_short = min(gt_H, gt_W)

    if ds_name in ('ucf101', 'ssv2'):
        # --- VideoFolderDataset path (UCF-101 / SSv2) ---
        # NOTE (new users): The default annotation CSVs below contain cluster-specific
        # video paths. Run `python tools/remap_annotation_paths.py` (see README.md) to
        # remap them to your local dataset root, or pass `--anno_path` / `--data_path`.
        _defaults = {
            'ucf101': {
                'data_path': None,
                # NOTE (new users): Update paths inside this CSV via tools/remap_annotation_paths.py
                'anno_sub': os.path.join('datasets', 'annotations',
                                         'ucf101', 'ucf101_test.csv'),
                'label': 'UCF-101',
                'split_label': 'test split',
            },
            'ssv2': {
                'data_path': None,
                # NOTE (new users): Update paths inside this CSV via tools/remap_annotation_paths.py
                'anno_sub': os.path.join('datasets', 'annotations',
                                         'ssv2', 'ssv2_val.csv'),
                'label': 'SSv2',
                'split_label': 'val split',
            },
        }
        ds_defaults = _defaults[ds_name]

        data_path = args.data_path or ds_defaults['data_path']

        anno = args.anno_path
        if anno is not None and anno.lower() == 'none':
            anno = None
        elif anno is None:
            default_anno = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                ds_defaults['anno_sub'])
            if os.path.isfile(default_anno):
                anno = default_anno

        num_frames = cfg.get('train_dataset', {}).get('args', {}).get(
            'videoset', {}).get('args', {}).get('num_frm_input', 8)

        ds_label = ds_defaults['label']
        if anno:
            print(f"Creating {ds_label} dataset")
            print(f"  Annotation ({ds_defaults['split_label']}): {anno}")
            if data_path:
                print(f"  Data path: {data_path}")
        else:
            if data_path is None:
                raise ValueError(
                    f"--data_path is required for {ds_name} when no "
                    f"annotation file is available.")
            print(f"Creating {ds_label} dataset from: {data_path}")
            print(f"  WARNING: no annotation file — evaluating ALL videos. "
                  f"Use --anno_path to restrict to a split.")

        dataset = VideoFolderDataset(data_path or '', num_frames=num_frames,
                                     resize=gt_short,
                                     crop_h=gt_H, crop_w=gt_W,
                                     anno_path=anno)
    else:
        # K400: build dataset from checkpoint config (preferring the repo's
        # annotation CSV over any cluster-specific path saved in the checkpoint)
        test_cfg = cfg.get('test_dataset')
        if test_cfg is None:
            print("Error: Checkpoint config does not contain test_dataset. "
                  "Use --anno_path to specify the annotation file.")
            return None
        if args.anno_path is not None:
            test_cfg['args']['videoset']['args']['anno_path'] = args.anno_path
        else:
            # NOTE (new users): Update paths inside this CSV via tools/remap_annotation_paths.py
            # or override with --anno_path /path/to/your_k400_val.csv.
            default_k400_anno = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                'datasets', 'annotations', 'k400', 'k400_val_25per_class.csv')
            if os.path.isfile(default_k400_anno):
                test_cfg['args']['videoset']['args']['anno_path'] = default_k400_anno
        print(f"Creating K400 dataset from checkpoint config...")
        print(f"  Annotation: {test_cfg['args']['videoset']['args']['anno_path']}")
        dataset = ds_module.make(test_cfg)

        if superres:
            dataset.transform = video_transforms.Compose([
                video_transforms.Resize(gt_short, interpolation='bilinear'),
                video_transforms.CenterCrop(size=(gt_H, gt_W)),
                volume_transforms.ClipToTensor(),
            ])

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=True,
        drop_last=False,
    )

    # AMP settings from checkpoint
    amp_cfg = cfg.get('amp', {})
    use_amp = amp_cfg.get('enabled', False)
    amp_dtype = (torch.bfloat16 if amp_cfg.get('dtype', 'bfloat16') == 'bfloat16'
                 else torch.float16)

    print(f"\n{'='*60}")
    print(f"{ds_name.upper()} Dataset Evaluation")
    print(f"{'='*60}")
    print(f"  Dataset size:    {len(dataset)} videos")
    print(f"  Batch size:      {args.batch_size}")
    print(f"  Num workers:     {args.num_workers}")
    print(f"  AMP:             {use_amp} ({amp_dtype})")
    if render_H is not None:
        print(f"  Render size:     {render_W}x{render_H} (native Gaussian)")
    if args.max_videos:
        print(f"  Max videos:      {args.max_videos}")
    print(f"{'='*60}\n")

    total_psnr = 0.0
    total_ssim = 0.0
    total_lpips = 0.0
    n_frames_for_perceptual = 0
    n_videos = 0
    save_vids = getattr(args, 'save_videos', False)

    if save_vids:
        vids_dir = os.path.join(args.output_dir, f'{ds_name}_videos')
        os.makedirs(vids_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Optional perceptual / distributional metrics
    # ------------------------------------------------------------------
    use_lpips = getattr(args, 'lpips', False)
    use_rfid = getattr(args, 'rfid', False)
    lpips_fn = None
    inception_model = None
    pred_feat_list = None
    gt_feat_list = None
    if use_lpips:
        try:
            import lpips as lpips_pkg
            lpips_fn = lpips_pkg.LPIPS(net='alex', verbose=False).to(device).eval()
            for p in lpips_fn.parameters():
                p.requires_grad_(False)
            print("  [METRICS] LPIPS (AlexNet) enabled.")
        except Exception as e:
            print(f"  [METRICS] WARNING: --lpips requested but lpips package "
                  f"failed to load ({e}); skipping.")
            use_lpips = False
    if use_rfid:
        try:
            from pytorch_fid.inception import InceptionV3
            block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[2048]
            inception_model = InceptionV3([block_idx]).to(device).eval()
            for p in inception_model.parameters():
                p.requires_grad_(False)
            pred_feat_list = []
            gt_feat_list = []
            print("  [METRICS] rFID (Inception-V3 pool3) enabled.")
        except Exception as e:
            print(f"  [METRICS] WARNING: --rfid requested but pytorch_fid failed "
                  f"to load ({e}); skipping.")
            use_rfid = False

    # ----- Optional temporal-consistency metric accumulators (Δ-PSNR, TCE, tLP).
    # Aggregated per-pair (not per-clip) so the dataset-level numbers are exact
    # MSE-weighted means, not biased by averaging in dB or per-clip space.
    use_temporal = getattr(args, 'temporal_metrics', False)
    temporal_lpips_fn = None
    temporal_acc = {
        'n_pairs': 0,
        'delta_mse_sum': 0.0,
        'tce_num_sum': 0.0,
        'tce_den_sum': 0.0,
        'tlp_sum': 0.0,
        'tlp_pairs': 0,  # tlp_pairs may be < n_pairs if LPIPS unavailable
    }
    if use_temporal:
        temporal_lpips_fn = _get_lpips_fn(device)
        if temporal_lpips_fn is None:
            print("  [METRICS] Temporal metrics enabled (Δ-PSNR, TCE); "
                  "tLP DISABLED (lpips package not importable).")
        else:
            print("  [METRICS] Temporal metrics enabled "
                  "(Δ-PSNR, TCE, tLP via shared LPIPS instance).")

    for batch in tqdm(loader, desc=f'{ds_name.upper()} eval'):
        gt = batch['gt'].to(device, non_blocking=True)
        B, C, T, H, W = gt.shape

        inp = _prepare_encoder_from_gt(gt, encode_H, encode_W)

        pe_scale = getattr(args, 'pe_scale', 1.0)
        eval_data = _hypernet_data_dict(inp, pe_scale)
        with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
            gaussian_model, params = model(eval_data)

        _do_refine = getattr(args, 'refine', False)
        if _do_refine:
            gt_flat_for_refine = gt.permute(0, 2, 1, 3, 4).reshape(
                B * T, C, H, W)
            params_fp32 = {k: v.float() for k, v in params.items()}
            with torch.enable_grad():
                refined = refine_gaussians(
                    gaussian_model, params_fp32, gt_flat_for_refine,
                    render_H=render_H, render_W=render_W,
                    num_steps=args.refine_steps, lr=args.refine_lr,
                    densify=args.densify,
                    densify_interval=args.densify_interval,
                    densify_until=args.densify_until)
            with torch.no_grad():
                pred = _render_from_params(
                    gaussian_model, refined, render_H, render_W)
        else:
            pred = _render_from_params(
                gaussian_model, params, render_H, render_W)

        BT = pred.shape[0]
        gt_flat = gt.permute(0, 2, 1, 3, 4).reshape(BT, C, H, W)

        if pred.shape[-2:] != gt_flat.shape[-2:]:
            raise RuntimeError(
                f"Prediction size {pred.shape[-2:]} != "
                f"GT size {gt_flat.shape[-2:]}. "
                f"Check --render_size matches dataset resolution.")

        mses = ((pred - gt_flat) ** 2).reshape(BT, -1).mean(dim=-1)
        psnr = (-10 * torch.log10(mses)).mean().item()

        ssim_v = compute_ssim(pred.contiguous(), gt_flat.contiguous(),
                              data_range=1.0, size_average=True).item()

        total_psnr += psnr * B
        total_ssim += ssim_v * B

        # ----- Optional spatial LPIPS (per-frame, averaged over BT) -----
        if use_lpips:
            with torch.no_grad():
                lpips_in_pred = (pred * 2.0 - 1.0).contiguous()
                lpips_in_gt = (gt_flat * 2.0 - 1.0).contiguous()
                lpips_vals = lpips_fn(lpips_in_pred, lpips_in_gt)
                lpips_mean_batch = lpips_vals.mean().item()
            total_lpips += lpips_mean_batch * BT
            n_frames_for_perceptual += BT

        # ----- Optional temporal metrics: per-clip in this batch -----
        if use_temporal:
            with torch.no_grad():
                pred_clip = pred.view(B, T, C, pred.shape[-2], pred.shape[-1])
                gt_clip = gt_flat.view(B, T, C, gt_flat.shape[-2], gt_flat.shape[-1])
                # Convert to (C, T, H, W) per clip and accumulate.
                for b in range(B):
                    g = gt_clip[b].permute(1, 0, 2, 3).contiguous()
                    p = pred_clip[b].permute(1, 0, 2, 3).contiguous()
                    tm = compute_temporal_metrics(
                        g, p, lpips_fn=temporal_lpips_fn, device=device)
                    if tm.get('n_pairs', 0) > 0:
                        temporal_acc['n_pairs'] += tm['n_pairs']
                        temporal_acc['delta_mse_sum'] += tm['delta_mse_sum']
                        temporal_acc['tce_num_sum'] += tm['tce_num_sum']
                        temporal_acc['tce_den_sum'] += tm['tce_den_sum']
                        if tm.get('tlp_sum') is not None:
                            temporal_acc['tlp_sum'] += tm['tlp_sum']
                            temporal_acc['tlp_pairs'] += tm['n_pairs']

        # ----- Optional rFID feature accumulation (per-frame, all of BT) -----
        if use_rfid:
            with torch.no_grad():
                fid_in_pred = pred
                fid_in_gt = gt_flat
                if fid_in_pred.shape[-1] != 299 or fid_in_pred.shape[-2] != 299:
                    fid_in_pred = F.interpolate(
                        fid_in_pred, size=(299, 299),
                        mode='bilinear', align_corners=False)
                    fid_in_gt = F.interpolate(
                        fid_in_gt, size=(299, 299),
                        mode='bilinear', align_corners=False)
                pred_feat = inception_model(fid_in_pred)[0]
                gt_feat = inception_model(fid_in_gt)[0]
                if pred_feat.dim() == 4:
                    pred_feat = pred_feat.squeeze(-1).squeeze(-1)
                    gt_feat = gt_feat.squeeze(-1).squeeze(-1)
                pred_feat_list.append(pred_feat.cpu().numpy())
                gt_feat_list.append(gt_feat.cpu().numpy())

        if save_vids:
            _, C_out, oH, oW = pred.shape
            pred_b = pred.view(B, T, C_out, oH, oW)
            gt_b = gt_flat.view(B, T, C, gt_flat.shape[-2], gt_flat.shape[-1])
            for b in range(B):
                idx = n_videos + b
                pred_frames = tensor_to_frames(pred_b[b].cpu())
                gt_frames = tensor_to_frames(gt_b[b].cpu())
                imageio.mimwrite(os.path.join(vids_dir, f'{idx:05d}_pred.mp4'),
                                 pred_frames, fps=args.fps, quality=8)
                imageio.mimwrite(os.path.join(vids_dir, f'{idx:05d}_gt.mp4'),
                                 gt_frames, fps=args.fps, quality=8)

        n_videos += B

        if args.max_videos and n_videos >= args.max_videos:
            break

    mean_psnr = total_psnr / max(n_videos, 1)
    mean_ssim = total_ssim / max(n_videos, 1)

    mean_lpips = None
    if use_lpips and n_frames_for_perceptual > 0:
        mean_lpips = total_lpips / n_frames_for_perceptual

    rfid_value = None
    if use_rfid and pred_feat_list and gt_feat_list:
        try:
            import numpy as _np
            from scipy import linalg as _linalg
            pred_feats = _np.concatenate(pred_feat_list, axis=0)
            gt_feats = _np.concatenate(gt_feat_list, axis=0)
            mu_p = pred_feats.mean(axis=0)
            mu_g = gt_feats.mean(axis=0)
            sigma_p = _np.cov(pred_feats, rowvar=False)
            sigma_g = _np.cov(gt_feats, rowvar=False)
            diff = mu_p - mu_g
            covmean, _ = _linalg.sqrtm(sigma_p.dot(sigma_g), disp=False)
            if _np.iscomplexobj(covmean):
                covmean = covmean.real
            rfid_value = float(diff.dot(diff) + _np.trace(sigma_p)
                               + _np.trace(sigma_g) - 2.0 * _np.trace(covmean))
        except Exception as e:
            print(f"  [METRICS] WARNING: rFID computation failed: {e}")

    delta_psnr_db = None
    tce_value = None
    tlp_value = None
    if use_temporal and temporal_acc['n_pairs'] > 0:
        n_pairs = temporal_acc['n_pairs']
        mean_delta_mse = temporal_acc['delta_mse_sum'] / n_pairs
        delta_psnr_db = float(10.0 * np.log10(4.0 / max(mean_delta_mse, 1e-12)))
        tce_value = float(temporal_acc['tce_num_sum']
                          / max(temporal_acc['tce_den_sum'], 1e-12))
        if temporal_acc['tlp_pairs'] > 0:
            tlp_value = float(temporal_acc['tlp_sum']
                              / temporal_acc['tlp_pairs'])

    print(f"\n{'='*60}")
    print(f"Results ({n_videos} videos)")
    print(f"{'='*60}")
    print(f"  PSNR:  {mean_psnr:.4f} dB")
    print(f"  SSIM:  {mean_ssim:.4f}")
    if mean_lpips is not None:
        print(f"  LPIPS: {mean_lpips:.4f}  (over {n_frames_for_perceptual} frames)")
    if rfid_value is not None:
        print(f"  rFID:  {rfid_value:.4f}")
    if delta_psnr_db is not None:
        print(f"  Δ-PSNR: {delta_psnr_db:.4f} dB  "
              f"(temporal fidelity, MAX^2=4 range; over "
              f"{temporal_acc['n_pairs']} pairs)")
        print(f"  TCE:    {tce_value:.6f}  (lower=better motion preservation)")
        if tlp_value is not None:
            print(f"  tLP:    {tlp_value:.6f}  (temporal LPIPS, lower=better)")
    print(f"{'='*60}")

    summary_path = os.path.join(args.output_dir,
                                 ds_name + '_eval_summary.txt')
    with open(summary_path, 'w') as f:
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write("Dataset: " + ds_name.upper() + f" ({n_videos} videos)\n")
        f.write(f"Batch size: {args.batch_size}\n")
        f.write(f"GT resolution: {gt_W}x{gt_H}\n")
        f.write(f"Encode resolution: {encode_W}x{encode_H}\n")
        if render_H is not None:
            f.write(f"Render resolution: {render_W}x{render_H}\n")
        f.write(f"\nPSNR: {mean_psnr:.4f} dB\n")
        f.write(f"SSIM: {mean_ssim:.4f}\n")
        if mean_lpips is not None:
            f.write(f"LPIPS: {mean_lpips:.6f}\n")
        if rfid_value is not None:
            f.write(f"rFID:  {rfid_value:.4f}\n")
        if delta_psnr_db is not None:
            f.write(f"Delta-PSNR (dB, MAX^2=4): {delta_psnr_db:.6f}\n")
            f.write(f"TCE (temporal consistency error): {tce_value:.6f}\n")
            if tlp_value is not None:
                f.write(f"tLP (temporal LPIPS): {tlp_value:.6f}\n")
            f.write(f"Temporal n_pairs aggregated: "
                    f"{temporal_acc['n_pairs']}\n")
    print(f"\nSaved summary: {summary_path}")

    json_path = getattr(args, 'results_json', None)
    if json_path:
        import json as _json
        record = {
            'checkpoint': args.checkpoint,
            'dataset': ds_name,
            'n_videos': int(n_videos),
            'n_frames_for_perceptual': int(n_frames_for_perceptual),
            'batch_size': int(args.batch_size),
            'gt_resolution': [int(gt_W), int(gt_H)],
            'encode_resolution': [int(encode_W), int(encode_H)],
            'render_resolution': (None if render_H is None
                                  else [int(render_W), int(render_H)]),
            'pe_scale': float(getattr(args, 'pe_scale', 1.0)),
            'psnr': float(mean_psnr),
            'ssim': float(mean_ssim),
            'lpips': (None if mean_lpips is None else float(mean_lpips)),
            'rfid':  (None if rfid_value is None else float(rfid_value)),
            'delta_psnr_db': delta_psnr_db,
            'tce': tce_value,
            'tlp': tlp_value,
            'n_temporal_pairs': int(temporal_acc['n_pairs']),
        }
        os.makedirs(os.path.dirname(os.path.abspath(json_path)) or '.',
                    exist_ok=True)
        with open(json_path, 'w') as fp:
            _json.dump(record, fp, indent=2)
        print(f"Saved JSON results: {json_path}")

    return {'psnr': mean_psnr, 'ssim': mean_ssim,
            'lpips': mean_lpips, 'rfid': rfid_value,
            'delta_psnr_db': delta_psnr_db, 'tce': tce_value, 'tlp': tlp_value,
            'n_videos': n_videos}


@torch.no_grad()
def eval_video_dir(model, args, render_H=None, render_W=None,
                   encode_H=None, encode_W=None,
                   grid_cols=None, grid_rows=None,
                   video_names=None):
    """Evaluate on all video sub-folders in a directory (e.g. UVG frame folders).

    Each immediate sub-directory of args.video_dir is treated as one video
    (a folder of sorted frame images).  Frames are loaded with optional
    subsampling (``--subsample``) and processed in non-overlapping windows of T
    frames (T taken from the model config) to handle arbitrarily long videos.
    Reports per-video and aggregate metrics.

    Args:
        video_names: Optional list of subdirectory names to evaluate. When
            provided, only these videos are evaluated instead of discovering
            all subdirectories under video_dir.
    """
    from pytorch_msssim import ssim as compute_ssim
    from pytorch_msssim import ms_ssim as compute_ms_ssim

    if encode_H is None:
        encode_H = args.resize
    if encode_W is None:
        encode_W = args.resize

    video_dir = args.video_dir
    if not os.path.isdir(video_dir):
        raise FileNotFoundError(f"Directory not found: {video_dir}")

    if video_names is not None:
        subdirs = video_names
    else:
        subdirs = sorted([
            d for d in os.listdir(video_dir)
            if os.path.isdir(os.path.join(video_dir, d))
        ])
    if not subdirs:
        # No subdirectories — treat video_dir itself as a single video folder
        video_dir, single_name = os.path.split(video_dir.rstrip('/'))
        subdirs = [single_name]

    # Model's expected temporal window
    T = getattr(model, 'num_frames', None)
    if T is None:
        T = 8
    print(f"  Model temporal window T = {T}")

    # Determine effective output resolution
    out_H = render_H if render_H is not None else encode_H
    out_W = render_W if render_W is not None else encode_W
    superres_render = (render_H is not None and
                       (render_H != encode_H or render_W != encode_W))

    # ---- Patch mode setup ----
    patch_mode = (grid_cols is not None and grid_rows is not None)
    overlap = getattr(args, 'patch_overlap', 0)
    if patch_mode:
        patch_H = render_H // grid_rows
        patch_W = render_W // grid_cols
        num_patches = grid_rows * grid_cols
        ext_patch_H = patch_H + 2 * overlap
        ext_patch_W = patch_W + 2 * overlap
        assert render_H % grid_rows == 0 and render_W % grid_cols == 0, \
            f"render_size {render_W}x{render_H} not evenly divisible by grid {grid_cols}x{grid_rows}"

    # ---- GT transform setup ----
    # Patch mode: GT at render resolution via resize-shortest-side + center crop.
    # Standard super-res: GT at render resolution, encoder = downscaled GT.
    # No super-res: encode and GT share the same resolution.
    gt_direct = None
    gt_crop = None
    gt_resize = None

    if patch_mode or superres_render:
        gt_resize = min(render_H, render_W)
        if render_H != render_W:
            gt_crop = (render_H, render_W)
    else:
        if encode_H == encode_W:
            gt_resize = encode_H
        else:
            gt_direct = (encode_H, encode_W)

    subsample = getattr(args, 'subsample', 1)
    eval_bs = getattr(args, 'eval_batch_size', 4)
    write_fps = _output_video_fps(args)

    print(f"\n{'='*60}")
    print(f"Evaluating {len(subdirs)} videos from: {video_dir}")
    if patch_mode:
        print(f"  Render resolution:  {render_W}x{render_H}")
        print(f"  Patch grid:         {grid_cols}x{grid_rows} "
              f"({num_patches} patches of {patch_W}x{patch_H})")
        if overlap > 0:
            print(f"  Patch overlap:      {overlap}px each side "
                  f"(extended to {ext_patch_W}x{ext_patch_H})")
        print(f"  Encoder resolution: {encode_W}x{encode_H} (per patch)")
    elif superres_render:
        print(f"  Render resolution:  {render_W}x{render_H}")
        print(f"  Encoder resolution: {encode_W}x{encode_H} (downscaled from GT)")
    else:
        print(f"  Encoder resolution: {encode_W}x{encode_H}")
    if encode_H != args.resize or encode_W != args.resize:
        print(f"  Training resolution: {args.resize}x{args.resize}")
    print(f"  Render mode:        native Gaussian")
    print(f"  Subsample factor:   {subsample}x")
    print(f"  MP4 write FPS:      {write_fps}"
          f"{' (source_fps/subsample)' if getattr(args, 'source_fps', None) else ''}")
    if subsample > 1 and getattr(args, 'source_fps', None) is None:
        print(f"  [WARNING] MP4 FPS={write_fps} with subsample={subsample}x makes motion "
              f"look ~{max(1, 30 // write_fps)}x too slow vs 30fps content. "
              f"For UVG use --source_fps 120.")
    print(f"  Chunk size (T):     {T}")
    print(f"  Eval batch size:    {eval_bs} chunks")
    print(f"{'='*60}\n")

    # ----- Optional perceptual / distributional metrics -----
    use_lpips = getattr(args, 'lpips', False)
    use_rfid = getattr(args, 'rfid', False)
    lpips_fn = None
    inception_model = None
    pred_feat_list = None
    gt_feat_list = None
    perceptual_device = args.device
    total_lpips = 0.0
    n_frames_for_perceptual = 0
    if use_lpips:
        try:
            import lpips as lpips_pkg
            lpips_fn = lpips_pkg.LPIPS(net='alex', verbose=False).to(
                perceptual_device).eval()
            for p in lpips_fn.parameters():
                p.requires_grad_(False)
            print("  [METRICS] LPIPS (AlexNet) enabled.")
        except Exception as e:
            print(f"  [METRICS] WARNING: --lpips requested but lpips package "
                  f"failed to load ({e}); skipping.")
            use_lpips = False
    if use_rfid:
        try:
            from pytorch_fid.inception import InceptionV3
            block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[2048]
            inception_model = InceptionV3([block_idx]).to(
                perceptual_device).eval()
            for p in inception_model.parameters():
                p.requires_grad_(False)
            pred_feat_list = []
            gt_feat_list = []
            print("  [METRICS] rFID (Inception-V3 pool3) enabled.")
        except Exception as e:
            print(f"  [METRICS] WARNING: --rfid requested but pytorch_fid failed "
                  f"to load ({e}); skipping.")
            use_rfid = False

    use_temporal = getattr(args, 'temporal_metrics', False)
    temporal_lpips_fn = None
    temporal_acc = {
        'n_pairs': 0,
        'delta_mse_sum': 0.0,
        'tce_num_sum': 0.0,
        'tce_den_sum': 0.0,
        'tlp_sum': 0.0,
        'tlp_pairs': 0,
    }
    if use_temporal:
        temporal_lpips_fn = _get_lpips_fn(perceptual_device)
        if temporal_lpips_fn is None:
            print("  [METRICS] Temporal metrics enabled (Δ-PSNR, TCE); "
                  "tLP DISABLED (lpips package not importable).")
        else:
            print("  [METRICS] Temporal metrics enabled "
                  "(Δ-PSNR, TCE, tLP via shared LPIPS instance).")

    def _accum_temporal(_pred_c, _gt_chunk):
        """Accumulate Δ-PSNR / TCE / tLP for one (C, T, H, W) chunk pair."""
        if not use_temporal:
            return
        if _gt_chunk.shape[1] < 2:
            return
        with torch.no_grad():
            tm = compute_temporal_metrics(
                _gt_chunk, _pred_c,
                lpips_fn=temporal_lpips_fn,
                device=perceptual_device,
            )
            if tm.get('n_pairs', 0) > 0:
                temporal_acc['n_pairs'] += tm['n_pairs']
                temporal_acc['delta_mse_sum'] += tm['delta_mse_sum']
                temporal_acc['tce_num_sum'] += tm['tce_num_sum']
                temporal_acc['tce_den_sum'] += tm['tce_den_sum']
                if tm.get('tlp_sum') is not None:
                    temporal_acc['tlp_sum'] += tm['tlp_sum']
                    temporal_acc['tlp_pairs'] += tm['n_pairs']

    def _accum_perceptual(_pred_c, _gt_chunk):
        """Accumulate LPIPS + Inception features for one (C,T,H,W) chunk pair.

        Both inputs are CPU tensors in [0,1]. We move only what we need to
        the GPU, accumulate LPIPS as a running sum, and concatenate Inception
        pool features on CPU.
        """
        nonlocal total_lpips, n_frames_for_perceptual
        if not (use_lpips or use_rfid):
            return
        with torch.no_grad():
            lp_pred = _pred_c.permute(1, 0, 2, 3).contiguous().to(
                perceptual_device, non_blocking=True)
            lp_gt = _gt_chunk.permute(1, 0, 2, 3).contiguous().to(
                perceptual_device, non_blocking=True)
            T_chunk = lp_pred.shape[0]
            if use_lpips:
                lp_in_pred = lp_pred * 2.0 - 1.0
                lp_in_gt = lp_gt * 2.0 - 1.0
                lp_vals = lpips_fn(lp_in_pred, lp_in_gt)
                total_lpips += lp_vals.mean().item() * T_chunk
                n_frames_for_perceptual += T_chunk
            if use_rfid:
                fid_in_pred = lp_pred
                fid_in_gt = lp_gt
                if (fid_in_pred.shape[-1] != 299
                        or fid_in_pred.shape[-2] != 299):
                    fid_in_pred = F.interpolate(
                        fid_in_pred, size=(299, 299),
                        mode='bilinear', align_corners=False)
                    fid_in_gt = F.interpolate(
                        fid_in_gt, size=(299, 299),
                        mode='bilinear', align_corners=False)
                pred_feat = inception_model(fid_in_pred)[0]
                gt_feat = inception_model(fid_in_gt)[0]
                if pred_feat.dim() == 4:
                    pred_feat = pred_feat.squeeze(-1).squeeze(-1)
                    gt_feat = gt_feat.squeeze(-1).squeeze(-1)
                pred_feat_list.append(pred_feat.cpu().numpy())
                gt_feat_list.append(gt_feat.cpu().numpy())

    all_results = {}

    for vi, name in enumerate(subdirs):
        vid_path = os.path.join(video_dir, name)
        print(f"\n[{vi+1}/{len(subdirs)}] {name}")
        print('-' * 40)

        raw_frames = load_raw_frames(vid_path, subsample=subsample,
                                     max_frames=args.num_frames)
        n_total = len(raw_frames)
        n_chunks = (n_total + T - 1) // T
        print(f"  Loaded {n_total} frames ({subsample}x subsample) "
              f"-> {n_chunks} chunks of {T}")

        # Build all T-frame chunks (with padding on the last one)
        chunks_raw = []
        actual_counts = []
        for ci in range(n_chunks):
            start = ci * T
            end = min(start + T, n_total)
            chunk = raw_frames[start:end]
            actual = len(chunk)
            if actual < T:
                chunk = chunk + [chunk[-1]] * (T - actual)
            chunks_raw.append(chunk)
            actual_counts.append(actual)

        # Pre-transform all chunks to GT tensors
        gt_tensors = []    # each (C, T, gt_H, gt_W)
        for chunk in chunks_raw:
            if gt_direct is not None:
                gt_t = transform_frames(chunk, None, direct_resize=gt_direct)
            else:
                gt_t = transform_frames(chunk, gt_resize, crop_size=gt_crop)
            gt_tensors.append(gt_t)

        all_psnr = []
        all_ssim = []
        all_msssim = []
        all_pred_frames = []
        all_gt_frames = []
        pe_scale = getattr(args, 'pe_scale', 1.0)

        if patch_mode:
            # ---- Patch-based inference ----
            # For each chunk: extract patches (with optional overlap for
            # seamless borders), downscale to encode_size, run model
            # per-patch, crop overlap margins, then reassemble.
            for ci in range(n_chunks):
                actual = actual_counts[ci]
                gt = gt_tensors[ci]  # (C, T, render_H, render_W)

                if overlap > 0:
                    gt_padded = F.pad(gt, (overlap, overlap, overlap, overlap),
                                      mode='reflect')
                else:
                    gt_padded = gt

                patches = []
                for r in range(grid_rows):
                    for c in range(grid_cols):
                        y = r * patch_H
                        x = c * patch_W
                        patches.append(
                            gt_padded[:, :, y:y + ext_patch_H, x:x + ext_patch_W])

                enc_patches = [
                    F.interpolate(p, size=(encode_H, encode_W),
                                  mode='bilinear', align_corners=False)
                    for p in patches
                ]
                batch_enc = torch.stack(enc_patches)  # (P, C, T, eH, eW)

                pred_patches = run_inference_batched(
                    model, batch_enc, args.device,
                    render_H=ext_patch_H, render_W=ext_patch_W,
                    pe_scale=pe_scale)
                # pred_patches: (P, T, C, ext_patch_H, ext_patch_W)

                if overlap > 0:
                    cropped = [pred_patches[i, :, :,
                               overlap:overlap + patch_H,
                               overlap:overlap + patch_W]
                               for i in range(num_patches)]
                else:
                    cropped = [pred_patches[i] for i in range(num_patches)]

                pred_full = reassemble_patches(
                    cropped, grid_rows, grid_cols, T)
                # pred_full: (T, C, render_H, render_W)

                pred_chunk = pred_full[:actual]
                gt_chunk = gt[:, :actual]

                pred_c = pred_chunk.permute(1, 0, 2, 3)
                mse_pf = ((gt_chunk - pred_c) ** 2).mean(dim=(0, 2, 3))
                psnr_pf = -10 * torch.log10(mse_pf.clamp(min=1e-10))
                all_psnr.extend(psnr_pf.tolist())

                gt_f = gt_chunk.permute(1, 0, 2, 3).contiguous()
                pred_f = pred_c.permute(1, 0, 2, 3).contiguous()
                for t in range(actual):
                    s = compute_ssim(pred_f[t:t+1], gt_f[t:t+1],
                                     data_range=1.0, size_average=True).item()
                    all_ssim.append(s)
                    # MS-SSIM needs min side > 160 px (5 scales, win 11)
                    if min(gt_f.shape[-2:]) > 160:
                        ms = compute_ms_ssim(pred_f[t:t+1], gt_f[t:t+1],
                                             data_range=1.0,
                                             size_average=True).item()
                        all_msssim.append(ms)

                _accum_perceptual(pred_c, gt_chunk)
                _accum_temporal(pred_c, gt_chunk)

                all_pred_frames.extend(tensor_to_frames(pred_chunk))
                all_gt_frames.extend(tensor_to_frames(gt_chunk))

        else:
            # ---- Standard inference ----
            enc_tensors = []
            for gt_t in gt_tensors:
                if superres_render:
                    enc_t = _prepare_encoder_from_gt_cthw(
                        gt_t, encode_H, encode_W)
                    enc_tensors.append(enc_t)
                else:
                    enc_tensors.append(gt_t)

            _do_refine = getattr(args, 'refine', False)
            for bi in range(0, n_chunks, eval_bs):
                batch_end = min(bi + eval_bs, n_chunks)
                batch_enc = torch.stack(
                    [enc_tensors[j] for j in range(bi, batch_end)])

                if _do_refine:
                    pred_batch = _batched_refine(
                        model, batch_enc, args,
                        [gt_tensors[j] for j in range(bi, batch_end)],
                        render_H=render_H, render_W=render_W,
                        pe_scale=pe_scale)
                else:
                    pred_batch = run_inference_batched(
                        model, batch_enc, args.device,
                        render_H=render_H, render_W=render_W,
                        pe_scale=pe_scale)

                for k, ci in enumerate(range(bi, batch_end)):
                    actual = actual_counts[ci]
                    pred_chunk = pred_batch[k, :actual]
                    gt_chunk = gt_tensors[ci][:, :actual]

                    pred_c = pred_chunk.permute(1, 0, 2, 3)
                    if pred_c.shape[-2:] != gt_chunk.shape[-2:]:
                        raise RuntimeError(
                            f"Prediction size {pred_c.shape[-2:]} != "
                            f"GT size {gt_chunk.shape[-2:]}. "
                            f"Check --render_size matches GT preparation.")

                    mse_pf = ((gt_chunk - pred_c) ** 2).mean(dim=(0, 2, 3))
                    psnr_pf = -10 * torch.log10(mse_pf.clamp(min=1e-10))
                    all_psnr.extend(psnr_pf.tolist())

                    gt_f = gt_chunk.permute(1, 0, 2, 3).contiguous()
                    pred_f = pred_c.permute(1, 0, 2, 3).contiguous()
                    for t in range(actual):
                        s = compute_ssim(pred_f[t:t+1], gt_f[t:t+1],
                                         data_range=1.0, size_average=True).item()
                        all_ssim.append(s)
                        if min(gt_f.shape[-2:]) > 160:
                            ms = compute_ms_ssim(pred_f[t:t+1], gt_f[t:t+1],
                                                 data_range=1.0,
                                                 size_average=True).item()
                            all_msssim.append(ms)

                    _accum_perceptual(pred_c, gt_chunk)
                    _accum_temporal(pred_c, gt_chunk)

                    all_pred_frames.extend(tensor_to_frames(pred_chunk))
                    all_gt_frames.extend(tensor_to_frames(gt_chunk))

        vid_psnr = np.mean(all_psnr)
        vid_ssim = np.mean(all_ssim)
        vid_msssim = np.mean(all_msssim) if all_msssim else None
        ms_str = ('' if vid_msssim is None
                  else f"  |  MS-SSIM: {vid_msssim:.4f}")
        print(f"  PSNR: {vid_psnr:.2f} dB  |  SSIM: {vid_ssim:.4f}{ms_str}  "
              f"({n_total} frames, {n_chunks} chunks)")

        all_results[name] = {
            'psnr': vid_psnr,
            'ssim_mean': vid_ssim,
            'msssim_mean': vid_msssim,
            'psnr_per_frame': all_psnr,
            'ssim_per_frame': all_ssim,
            'n_frames': n_total,
            'n_chunks': n_chunks,
        }

        # Save outputs per video
        vid_out = os.path.join(args.output_dir, name)
        os.makedirs(vid_out, exist_ok=True)
        if all_pred_frames:
            if args.side_by_side:
                comp_path = os.path.join(vid_out, f'{name}_comparison.mp4')
                create_comparison_video(all_gt_frames, all_pred_frames,
                                        comp_path, write_fps)
            gt_vid_path = os.path.join(vid_out, f'{name}_gt.mp4')
            pred_vid_path = os.path.join(vid_out, f'{name}_pred.mp4')
            imageio.mimwrite(gt_vid_path, all_gt_frames, fps=write_fps, quality=8)
            imageio.mimwrite(pred_vid_path, all_pred_frames, fps=write_fps, quality=8)
            print(f"  Saved GT video: {gt_vid_path}")
            print(f"  Saved pred video: {pred_vid_path}")
            if args.save_frames:
                save_individual_frames(all_gt_frames, all_pred_frames, vid_out)

    # Aggregate
    psnrs = [m['psnr'] for m in all_results.values()]
    ssims = [m['ssim_mean'] for m in all_results.values()]
    msssims = [m['msssim_mean'] for m in all_results.values()
               if m.get('msssim_mean') is not None]
    mean_psnr = np.mean(psnrs)
    mean_ssim = np.mean(ssims)
    mean_msssim = np.mean(msssims) if msssims else None

    mean_lpips = None
    if use_lpips and n_frames_for_perceptual > 0:
        mean_lpips = total_lpips / n_frames_for_perceptual

    rfid_value = None
    if use_rfid and pred_feat_list and gt_feat_list:
        try:
            from scipy import linalg as _linalg
            pred_feats = np.concatenate(pred_feat_list, axis=0)
            gt_feats = np.concatenate(gt_feat_list, axis=0)
            mu_p = pred_feats.mean(axis=0)
            mu_g = gt_feats.mean(axis=0)
            sigma_p = np.cov(pred_feats, rowvar=False)
            sigma_g = np.cov(gt_feats, rowvar=False)
            diff = mu_p - mu_g
            covmean, _ = _linalg.sqrtm(sigma_p.dot(sigma_g), disp=False)
            if np.iscomplexobj(covmean):
                covmean = covmean.real
            rfid_value = float(diff.dot(diff) + np.trace(sigma_p)
                               + np.trace(sigma_g) - 2.0 * np.trace(covmean))
        except Exception as e:
            print(f"  [METRICS] WARNING: rFID computation failed: {e}")

    delta_psnr_db = None
    tce_value = None
    tlp_value = None
    if use_temporal and temporal_acc['n_pairs'] > 0:
        n_pairs = temporal_acc['n_pairs']
        mean_delta_mse = temporal_acc['delta_mse_sum'] / n_pairs
        delta_psnr_db = float(10.0 * np.log10(4.0 / max(mean_delta_mse, 1e-12)))
        tce_value = float(temporal_acc['tce_num_sum']
                          / max(temporal_acc['tce_den_sum'], 1e-12))
        if temporal_acc['tlp_pairs'] > 0:
            tlp_value = float(temporal_acc['tlp_sum']
                              / temporal_acc['tlp_pairs'])

    print(f"\n{'='*60}")
    print(f"AGGREGATE  ({len(subdirs)} videos)")
    print(f"  Mean PSNR: {mean_psnr:.4f} dB")
    print(f"  Mean SSIM: {mean_ssim:.4f}")
    if mean_msssim is not None:
        print(f"  Mean MS-SSIM: {mean_msssim:.4f}")
    if mean_lpips is not None:
        print(f"  Mean LPIPS: {mean_lpips:.4f}  "
              f"(over {n_frames_for_perceptual} frames)")
    if rfid_value is not None:
        print(f"  rFID:      {rfid_value:.4f}")
    if delta_psnr_db is not None:
        print(f"  Δ-PSNR:    {delta_psnr_db:.4f} dB  "
              f"(over {temporal_acc['n_pairs']} pairs)")
        print(f"  TCE:       {tce_value:.6f}")
        if tlp_value is not None:
            print(f"  tLP:       {tlp_value:.6f}")
    print(f"{'='*60}")

    # Per-video table
    hdr = f"{'Video':<40} {'PSNR':>8} {'SSIM':>8} {'Frames':>7}"
    print(f"\n{hdr}")
    print('-' * len(hdr))
    for name in subdirs:
        m = all_results[name]
        print(f"{name:<40} {m['psnr']:>8.2f} {m['ssim_mean']:>8.4f} {m['n_frames']:>7d}")
    print('-' * len(hdr))
    print(f"{'Mean':<40} {mean_psnr:>8.2f} {mean_ssim:>8.4f}")

    # Save summary
    summary_path = os.path.join(args.output_dir, 'video_dir_eval_summary.txt')
    with open(summary_path, 'w') as f:
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Video directory: {video_dir}\n")
        f.write(f"Number of videos: {len(subdirs)}\n")
        f.write(f"Subsample factor: {subsample}x\n")
        if patch_mode:
            f.write(f"Render resolution: {render_W}x{render_H}\n")
            f.write(f"Patch grid: {grid_cols}x{grid_rows} "
                    f"({num_patches} patches of {patch_W}x{patch_H})\n")
            f.write(f"Encoder resolution: {encode_W}x{encode_H} (per patch)\n")
        elif superres_render:
            f.write(f"Render resolution: {render_W}x{render_H}\n")
            f.write(f"Encoder resolution: {encode_W}x{encode_H} (downscaled from GT)\n")
        else:
            f.write(f"Encoder resolution: {encode_W}x{encode_H}\n")
        f.write(f"Training resolution: {args.resize}x{args.resize}\n")
        f.write(f"Chunk size (T): {T}\n")
        f.write(f"\nMean PSNR: {mean_psnr:.4f} dB\n")
        f.write(f"Mean SSIM: {mean_ssim:.4f}\n")
        if mean_msssim is not None:
            f.write(f"Mean MS-SSIM: {mean_msssim:.4f}\n")
        if mean_lpips is not None:
            f.write(f"Mean LPIPS: {mean_lpips:.6f}\n")
        if rfid_value is not None:
            f.write(f"rFID: {rfid_value:.4f}\n")
        if delta_psnr_db is not None:
            f.write(f"Delta-PSNR (dB, MAX^2=4): {delta_psnr_db:.6f}\n")
            f.write(f"TCE: {tce_value:.6f}\n")
            if tlp_value is not None:
                f.write(f"tLP: {tlp_value:.6f}\n")
            f.write(f"Temporal n_pairs: {temporal_acc['n_pairs']}\n")
        f.write(f"\n{hdr}\n")
        f.write('-' * len(hdr) + '\n')
        for name in subdirs:
            m = all_results[name]
            f.write(f"{name:<40} {m['psnr']:>8.4f} {m['ssim_mean']:>8.4f} {m['n_frames']:>7d}\n")
    print(f"\nSaved summary: {summary_path}")

    json_path = getattr(args, 'results_json', None)
    if json_path:
        import json as _json
        record = {
            'checkpoint': args.checkpoint,
            'dataset': getattr(args, 'dataset', None) or 'video_dir',
            'video_dir': video_dir,
            'n_videos': int(len(subdirs)),
            'n_frames_for_perceptual': int(n_frames_for_perceptual),
            'subsample': int(subsample),
            'gt_resolution': [int(out_W), int(out_H)],
            'encode_resolution': [int(encode_W), int(encode_H)],
            'render_resolution': (None if render_H is None
                                  else [int(render_W), int(render_H)]),
            'patch_grid': (None if not patch_mode
                           else [int(grid_cols), int(grid_rows)]),
            'pe_scale': float(getattr(args, 'pe_scale', 1.0)),
            'psnr': float(mean_psnr),
            'ssim': float(mean_ssim),
            'msssim': (None if mean_msssim is None else float(mean_msssim)),
            'lpips': (None if mean_lpips is None else float(mean_lpips)),
            'rfid':  (None if rfid_value is None else float(rfid_value)),
            'delta_psnr_db': delta_psnr_db,
            'tce': tce_value,
            'tlp': tlp_value,
            'n_temporal_pairs': int(temporal_acc['n_pairs']),
            'per_video_psnr': {k: float(v['psnr'])
                               for k, v in all_results.items()},
            'per_video_ssim': {k: float(v['ssim_mean'])
                               for k, v in all_results.items()},
            'per_video_msssim': {k: (None if v.get('msssim_mean') is None
                                     else float(v['msssim_mean']))
                                 for k, v in all_results.items()},
        }
        os.makedirs(os.path.dirname(os.path.abspath(json_path)) or '.',
                    exist_ok=True)
        with open(json_path, 'w') as fp:
            _json.dump(record, fp, indent=2)
        print(f"Saved JSON results: {json_path}")

    return all_results


def main():
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Parse encode size (defaults to --resize, i.e. training resolution)
    if args.encode_size is not None:
        if 'x' in str(args.encode_size).lower():
            encode_W, encode_H = map(int, str(args.encode_size).lower().split('x'))
        else:
            encode_H = encode_W = int(args.encode_size)
    else:
        encode_H, encode_W = args.resize, args.resize

    # Parse render size
    render_H, render_W = None, None
    if args.render_size is not None:
        if 'x' in str(args.render_size).lower():
            render_W, render_H = map(int, str(args.render_size).lower().split('x'))
        else:
            render_H = render_W = int(args.render_size)

    # Parse patch grid
    grid_cols, grid_rows = None, None
    if args.patch_grid is not None:
        grid_cols, grid_rows = map(int, args.patch_grid.lower().split('x'))
        if render_H is None:
            print("Error: --patch_grid requires --render_size.")
            return

    # Load model
    model, cfg = load_checkpoint(args.checkpoint, args.device)

    if encode_H != args.resize or encode_W != args.resize:
        print(f"  High-res encoding: {encode_W}x{encode_H} "
              f"(training res: {args.resize}x{args.resize})")

    # Auto-create a sub-directory under output_dir named after the model config,
    # checkpoint epoch, dataset, and render resolution so different runs don't overwrite.
    save_path = cfg.get('save_path', '')
    model_name = os.path.basename(save_path) if save_path else 'unknown_model'
    ckpt_stem = os.path.splitext(os.path.basename(args.checkpoint))[0]

    if args.dataset:
        ds_tag = args.dataset
    elif args.video_dir:
        ds_tag = os.path.basename(args.video_dir.rstrip('/'))
    elif args.video:
        ds_tag = os.path.splitext(os.path.basename(args.video.rstrip('/')))[0]
    else:
        ds_tag = 'eval'

    if render_H is not None:
        res_tag = f"{render_W}x{render_H}"
        if grid_cols is not None:
            res_tag += f"_patch{grid_cols}x{grid_rows}"
    elif encode_H != args.resize or encode_W != args.resize:
        res_tag = f"enc{encode_W}x{encode_H}"
    else:
        res_tag = f"{args.resize}x{args.resize}"
    if args.refine:
        res_tag += f"_refine{args.refine_steps}"
        if args.densify:
            res_tag += "_densify"
    run_dir = os.path.join(args.output_dir, f"{model_name}_{ckpt_stem}_{ds_tag}_{res_tag}")
    os.makedirs(run_dir, exist_ok=True)
    args.output_dir = run_dir
    print(f"  Output directory: {args.output_dir}")
    if args.refine:
        print(f"  [REFINE] Test-time refinement enabled: "
              f"{args.refine_steps} steps, lr={args.refine_lr}"
              f"{', densify' if args.densify else ''}")

    # === Dataset evaluation mode ===
    if args.dataset:
        if args.dataset in ('davis', 'uvg'):
            # NOTE (new users): Update paths inside datasets/annotations/{davis,uvg}/*.csv
            # via tools/remap_annotation_paths.py, or override with --data_path / --anno_path.
            _frame_dir_defaults = {
                'davis': ('datasets/annotations/davis/davis.csv', 'data/DAVIS/JPEGImages/480p'),
                'uvg':   ('datasets/annotations/uvg/uvg.csv',     'data/UVG'),
            }
            default_anno_rel, fallback_dir = _frame_dir_defaults[args.dataset]

            video_names = None
            csv_parent_dir = None
            anno = args.anno_path
            if anno is None:
                default_anno = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), default_anno_rel)
                if os.path.isfile(default_anno):
                    anno = default_anno

            if anno is not None and anno.lower() != 'none':
                import pandas as pd
                df = pd.read_csv(anno, header=None)
                paths = [str(p).strip().rstrip('/') for p in df.iloc[:, 0]]
                video_names = [os.path.basename(p) for p in paths]
                if paths:
                    csv_parent_dir = os.path.dirname(paths[0])
                print(f"{args.dataset.upper()} annotation: {anno} ({len(video_names)} videos)")

            args.video_dir = args.data_path or args.video_dir or csv_parent_dir or fallback_dir
            if video_names is None:
                print(f"{args.dataset.upper()}: evaluating all subdirectories in {args.video_dir}")

            eval_video_dir(model, args, render_H=render_H, render_W=render_W,
                           encode_H=encode_H, encode_W=encode_W,
                           grid_cols=grid_cols, grid_rows=grid_rows,
                           video_names=video_names)
        else:
            eval_dataset(model, cfg, args, render_H=render_H, render_W=render_W,
                         encode_H=encode_H, encode_W=encode_W)
        print(f"\nDone! Results saved to: {args.output_dir}")
        return

    # === Multi-video directory evaluation mode (e.g. UVG) ===
    if args.video_dir is not None:
        eval_video_dir(model, args, render_H=render_H, render_W=render_W,
                       encode_H=encode_H, encode_W=encode_W,
                       grid_cols=grid_cols, grid_rows=grid_rows)
        print(f"\nDone! Results saved to: {args.output_dir}")
        return

    # === Single video evaluation mode ===
    if args.video is None:
        print("Error: --video, --video_dir, or --dataset is required.")
        return

    # Default num_frames for single-video mode
    if args.num_frames is None:
        args.num_frames = 8
    
    # Determine effective output resolution for GT comparison
    out_H = render_H if render_H is not None else encode_H
    out_W = render_W if render_W is not None else encode_W

    superres_render = (render_H is not None and
                       (render_H != encode_H or render_W != encode_W))
    patch_mode = (grid_cols is not None and grid_rows is not None)

    if patch_mode:
        patch_H = render_H // grid_rows
        patch_W = render_W // grid_cols
        num_patches = grid_rows * grid_cols
        overlap = getattr(args, 'patch_overlap', 0)
        ext_patch_H = patch_H + 2 * overlap
        ext_patch_W = patch_W + 2 * overlap
        gt_resize = min(render_H, render_W)
        gt_crop = (render_H, render_W) if render_H != render_W else None
        gt_tensor, raw_frames = load_video_frames(
            args.video, args.num_frames, resize=gt_resize, crop_size=gt_crop)
        print(f"\nPatch-based evaluation: {render_W}x{render_H} -> "
              f"{grid_cols}x{grid_rows} patches of {patch_W}x{patch_H}")
        if overlap > 0:
            print(f"  Overlap: {overlap}px each side "
                  f"(extended to {ext_patch_W}x{ext_patch_H})")

        if overlap > 0:
            gt_padded = F.pad(gt_tensor,
                              (overlap, overlap, overlap, overlap),
                              mode='reflect')
        else:
            gt_padded = gt_tensor

        patches = []
        for r in range(grid_rows):
            for c in range(grid_cols):
                y = r * patch_H
                x = c * patch_W
                patches.append(
                    gt_padded[:, :, y:y + ext_patch_H, x:x + ext_patch_W])

        enc_patches = [
            F.interpolate(p, size=(encode_H, encode_W),
                          mode='bilinear', align_corners=False)
            for p in patches
        ]
        batch_enc = torch.stack(enc_patches)
        pred_patches = run_inference_batched(
            model, batch_enc, args.device,
            render_H=ext_patch_H, render_W=ext_patch_W,
            pe_scale=args.pe_scale)

        if overlap > 0:
            cropped = [pred_patches[i, :, :,
                       overlap:overlap + patch_H,
                       overlap:overlap + patch_W]
                       for i in range(num_patches)]
        else:
            cropped = [pred_patches[i] for i in range(num_patches)]

        pred_tensor = reassemble_patches(
            cropped, grid_rows, grid_cols, gt_tensor.shape[1])

    elif superres_render:
        gt_resize = min(render_H, render_W)
        gt_crop = (render_H, render_W) if render_H != render_W else None
        gt_tensor, raw_frames = load_video_frames(
            args.video, args.num_frames, resize=gt_resize, crop_size=gt_crop)
        encoder_tensor = _prepare_encoder_from_gt_cthw(
            gt_tensor, encode_H, encode_W)
        print(f"\nHigher-resolution rendering: encode at {encode_W}x{encode_H}, "
              f"render natively at {render_W}x{render_H}")
        if args.refine:
            pred_tensor = _single_video_refine(
                model, encoder_tensor, gt_tensor, args,
                render_H=render_H, render_W=render_W)
        else:
            pred_tensor = run_inference(
                model, encoder_tensor, args.device,
                render_H=render_H, render_W=render_W,
                pe_scale=args.pe_scale)
    else:
        if encode_H == encode_W:
            encoder_tensor, raw_frames = load_video_frames(
                args.video, args.num_frames, encode_H)
        else:
            encoder_tensor, raw_frames = load_video_frames(
                args.video, args.num_frames,
                direct_resize=(encode_H, encode_W))
        gt_tensor = encoder_tensor
        if args.refine:
            pred_tensor = _single_video_refine(
                model, encoder_tensor, gt_tensor, args,
                render_H=render_H, render_W=render_W)
        else:
            pred_tensor = run_inference(model, encoder_tensor, args.device,
                                        render_H=render_H, render_W=render_W,
                                        pe_scale=args.pe_scale)

    print(f"\nRunning inference on {args.num_frames} frames...")
    
    # Compute metrics
    # gt_tensor is (C, T, H, W), pred_tensor is (T, C, H, W)
    gt_for_metrics = gt_tensor  # (C, T, H, W)
    pred_for_metrics = pred_tensor.permute(1, 0, 2, 3)  # (T, C, H, W) -> (C, T, H, W)
    
    metrics = compute_metrics(gt_for_metrics, pred_for_metrics)
    temporal_metrics = compute_temporal_metrics(gt_for_metrics, pred_for_metrics)
    metrics.update(temporal_metrics)
    
    print(f"\nMetrics:")
    print(f"  PSNR: {metrics['psnr']:.2f} dB")
    print(f"  MSE: {metrics['mse']:.6f}")
    print(f"  Per-frame PSNR: {[f'{p:.2f}' for p in metrics['psnr_per_frame']]}")
    print(f"\nTemporal Consistency:")
    print(f"  PSNR std (lower=better): {metrics['psnr_std']:.4f}")
    print(f"  SSIM mean: {metrics['ssim_mean']:.4f}, std: {metrics['ssim_std']:.4f}")
    if 'delta_psnr_db' in metrics:
        print(f"  Δ-PSNR (temporal fidelity, MAX=2 range): "
              f"{metrics['delta_psnr_db']:.2f} dB")
        print(f"  TCE (temporal consistency error): {metrics['tce']:.4f}")
    if metrics.get('tLP') is not None:
        print(f"  tLP (temporal LPIPS, lower=better): {metrics['tLP']:.4f}")
    
    # Convert tensors to frame lists
    gt_frames = tensor_to_frames(gt_tensor)
    pred_frames = tensor_to_frames(pred_tensor)
    
    # Get video name for output files (strip trailing slash for directory paths)
    video_name = os.path.splitext(os.path.basename(args.video.rstrip('/')))[0]
    
    # Create comparison video
    if args.side_by_side:
        comparison_path = os.path.join(args.output_dir, f'{video_name}_comparison.mp4')
        create_comparison_video(gt_frames, pred_frames, comparison_path, args.fps)
    
    # Create separate GT and predicted videos
    gt_video_path = os.path.join(args.output_dir, f'{video_name}_gt.mp4')
    pred_video_path = os.path.join(args.output_dir, f'{video_name}_pred.mp4')
    
    imageio.mimwrite(gt_video_path, gt_frames, fps=args.fps, quality=8)
    imageio.mimwrite(pred_video_path, pred_frames, fps=args.fps, quality=8)
    print(f"  Saved GT video: {gt_video_path}")
    print(f"  Saved Predicted video: {pred_video_path}")
    
    # Save individual frames if requested
    if args.save_frames:
        save_individual_frames(gt_frames, pred_frames, args.output_dir)
    
    # Save metrics to file
    metrics_path = os.path.join(args.output_dir, f'{video_name}_metrics.txt')
    with open(metrics_path, 'w') as f:
        f.write(f"Video: {args.video}\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Number of frames: {args.num_frames}\n")
        if patch_mode:
            f.write(f"Render resolution: {render_W}x{render_H}\n")
            f.write(f"Patch grid: {grid_cols}x{grid_rows} "
                    f"({num_patches} patches of {patch_W}x{patch_H})\n")
            f.write(f"Encoder resolution: {encode_W}x{encode_H} (per patch)\n")
        elif superres_render:
            f.write(f"Render resolution: {render_W}x{render_H}\n")
            f.write(f"Encoder resolution: {encode_W}x{encode_H} (downscaled from GT)\n")
        else:
            f.write(f"Render resolution: {out_W}x{out_H}\n")
            f.write(f"Encoder resolution: {encode_W}x{encode_H}\n")
        f.write(f"Training resolution: {args.resize}x{args.resize}\n")
        f.write(f"\nReconstruction Metrics:\n")
        f.write(f"  PSNR: {metrics['psnr']:.4f} dB\n")
        f.write(f"  MSE: {metrics['mse']:.6f}\n")
        f.write(f"\nPer-frame PSNR:\n")
        for i, psnr_val in enumerate(metrics.get('psnr_per_frame', [])):
            f.write(f"  Frame {i}: {psnr_val:.4f} dB\n")
        f.write(f"\nTemporal Consistency Metrics:\n")
        f.write(f"  PSNR std: {metrics.get('psnr_std', 'N/A')}\n")
        f.write(f"  SSIM mean: {metrics.get('ssim_mean', 'N/A')}\n")
        f.write(f"  SSIM std: {metrics.get('ssim_std', 'N/A')}\n")
        if 'delta_psnr_db' in metrics:
            f.write(f"  Delta PSNR (range-aware, MAX=2): "
                    f"{metrics['delta_psnr_db']:.4f} dB\n")
            f.write(f"  TCE (temporal consistency error): {metrics['tce']:.6f}\n")
        if metrics.get('tLP') is not None:
            f.write(f"  tLP (temporal LPIPS): {metrics['tLP']:.6f}\n")
        f.write(f"\nPer-frame SSIM:\n")
        for i, s in enumerate(metrics.get('ssim_per_frame', [])):
            f.write(f"  Frame {i}: {s:.4f}\n")
    print(f"  Saved metrics: {metrics_path}")
    
    print(f"\nDone! All outputs saved to: {args.output_dir}")


if __name__ == '__main__':
    main()

