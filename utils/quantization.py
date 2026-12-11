"""
Hypernetwork Quantization Utilities

This module provides utilities for quantizing hypernetwork model weights,
following the approach from HNeRV (https://github.com/haochen-rye/HNeRV).

The key idea from HNeRV's quant_tensor:
1. Try multiple quantization strategies (per-tensor, per-axis-0, per-axis-1, etc.)
2. Pick the strategy with minimum reconstruction error
3. Store min/scale as float16 for per-axis quantization
4. Return uint8 for quantized values
"""

import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from copy import deepcopy
from typing import Dict, Tuple, List, Any
from datetime import datetime
from dahuffman import HuffmanCodec


def quant_tensor(t: torch.Tensor, bits: int = 8) -> Tuple[Dict, torch.Tensor]:
    """
    Quantize a tensor to specified bit precision.
    
    This function follows HNeRV's quant_tensor implementation:
    - Tries quantization over the whole tensor AND along each axis
    - Picks the best quantization based on reconstruction error
    - Stores min/scale as float16 for per-axis to save space
    - Returns uint8 for quantized values
    
    Args:
        t: Input tensor to quantize
        bits: Number of bits for quantization (default: 8)
    
    Returns:
        quant_dict: Dictionary containing 'quant' (uint8), 'min', 'scale'
        dequant_tensor: Dequantized tensor (for evaluation)
    """
    tmin_scale_list = []
    
    # Strategy 1: Quantize over the whole tensor
    t_min, t_max = t.min(), t.max()
    scale = (t_max - t_min) / (2**bits - 1)
    tmin_scale_list.append([t_min, scale])
    
    # Strategy 2+: Quantize along each axis (if overhead is small enough)
    for axis in range(t.dim()):
        t_min_axis = t.min(axis, keepdim=True)[0]
        t_max_axis = t.max(axis, keepdim=True)[0]
        
        # Only use per-axis quantization if overhead is < 2% of total elements
        if t_min_axis.nelement() / t.nelement() < 0.02:
            scale_axis = (t_max_axis - t_min_axis) / (2**bits - 1)
            # Store as float16 to save space (matching HNeRV)
            tmin_scale_list.append([t_min_axis.to(torch.float16), scale_axis.to(torch.float16)])
    
    # Try each quantization strategy and compute reconstruction error
    quant_t_list, new_t_list, err_t_list = [], [], []
    for t_min, scale in tmin_scale_list:
        t_min_expanded = t_min.expand_as(t)
        scale_expanded = scale.expand_as(t)
        
        # Quantize
        quant_t = ((t - t_min_expanded) / (scale_expanded + 1e-19)).round().clamp(0, 2**bits - 1)
        
        # Dequantize
        new_t = t_min_expanded + scale_expanded * quant_t
        
        # Compute reconstruction error
        err_t = (t - new_t).abs().mean()
        
        quant_t_list.append(quant_t)
        new_t_list.append(new_t)
        err_t_list.append(err_t)
    
    # Choose the best quantization (minimum reconstruction error)
    best_err_t = min(err_t_list)
    best_quant_idx = err_t_list.index(best_err_t)
    best_new_t = new_t_list[best_quant_idx]
    best_quant_t = quant_t_list[best_quant_idx].to(torch.uint8)
    best_tmin = tmin_scale_list[best_quant_idx][0]
    best_scale = tmin_scale_list[best_quant_idx][1]
    
    quant_dict = {
        'quant': best_quant_t,
        'min': best_tmin,
        'scale': best_scale
    }
    
    return quant_dict, best_new_t


def dequant_tensor(quant_dict: Dict) -> torch.Tensor:
    """
    Dequantize a quantized tensor.
    
    This function EXACTLY follows HNeRV's dequant_tensor implementation.
    
    Args:
        quant_dict: Dictionary from quant_tensor containing 'quant', 'min', 'scale'
    
    Returns:
        Dequantized tensor
    """
    quant_t = quant_dict['quant']
    tmin = quant_dict['min']
    scale = quant_dict['scale']
    
    # Expand min and scale to match quant tensor shape and compute dequantized value
    new_t = tmin.expand_as(quant_t) + scale.expand_as(quant_t) * quant_t.float()
    
    return new_t


def quant_model(model: nn.Module, quant_model_bit: int = 8, 
                exclude_encoder: bool = True) -> Tuple[List[nn.Module], Dict]:
    """
    Quantize model weights following HNeRV's quant_model function.
    
    This function follows HNeRV's approach:
    1. Create a list with [original_model, quantized_model]
    2. For quantized model, quantize all non-encoder weights
    3. Return both the model list and the quantized checkpoint
    
    Args:
        model: PyTorch model to quantize
        quant_model_bit: Number of bits for quantization (use -1 to disable)
        exclude_encoder: If True, exclude encoder weights from quantization
    
    Returns:
        model_list: [original_model, quantized_model] (or just [original] if quant_model_bit == -1)
        quant_ckt: Dictionary containing quantized weights, or None if disabled
    """
    model_list = [deepcopy(model)]
    
    if quant_model_bit == -1:
        return model_list, None
    
    # Create quantized model
    cur_model = deepcopy(model)
    cur_ckt = cur_model.state_dict()
    quant_ckt = {}
    
    encoder_k_list = []
    
    for k, v in cur_ckt.items():
        if exclude_encoder and 'encoder' in k.lower():
            encoder_k_list.append(k)
        else:
            # Quantize this weight tensor
            quant_v, new_v = quant_tensor(v, quant_model_bit)
            quant_ckt[k] = quant_v
            cur_ckt[k] = new_v
    
    # Remove encoder keys from quantized checkpoint
    for encoder_k in encoder_k_list:
        if encoder_k in quant_ckt:
            del quant_ckt[encoder_k]
    
    # Load dequantized weights into model
    cur_model.load_state_dict(cur_ckt)
    model_list.append(cur_model)
    
    return model_list, quant_ckt

def compute_model_size(model: nn.Module, 
                       quant_bit: int = 8,
                       exclude_encoder: bool = True) -> Dict[str, float]:
    """
    Compute model size before and after quantization.
    
    Args:
        model: PyTorch model
        quant_bit: Number of bits for quantization
        exclude_encoder: Whether to exclude encoder from quantization
    
    Returns:
        Dictionary with size statistics in MB
    """
    state_dict = model.state_dict()
    
    original_bits = 0
    quant_bits = 0
    encoder_bits = 0
    
    for k, v in state_dict.items():
        if v.dtype.is_floating_point:
            param_bits = v.numel() * torch.finfo(v.dtype).bits
        else:
            param_bits = v.numel() * 8
        
        if exclude_encoder and 'encoder' in k.lower():
            encoder_bits += param_bits
            quant_bits += param_bits  # Encoder not quantized
        else:
            original_bits += param_bits
            quant_bits += v.numel() * quant_bit
            # Add overhead for min/scale (16 bits each for float16)
            quant_bits += 2 * 16
    
    return {
        'original_size_mb': (original_bits + encoder_bits) / 8 / 1024 / 1024,
        'quant_size_mb': quant_bits / 8 / 1024 / 1024,
        'compression_ratio': (original_bits + encoder_bits) / quant_bits if quant_bits > 0 else 1.0,
        'encoder_size_mb': encoder_bits / 8 / 1024 / 1024,
    }


def huffman_encode_checkpoint(quant_checkpoint: Dict) -> Dict:
    """
    Apply Huffman coding to quantized checkpoint for entropy estimation.
    
    Args:
        quant_checkpoint: Dictionary of quantized tensors from quant_model
    
    Returns:
        Dictionary with Huffman coding statistics
    """
    all_values = []
    min_scale_len = 0
    
    for k, layer_dict in quant_checkpoint.items():
        all_values.extend(layer_dict['quant'].flatten().tolist())
        min_scale_len += layer_dict['min'].nelement() + layer_dict['scale'].nelement()
    
    # Get frequency distribution
    unique, counts = np.unique(all_values, return_counts=True)
    num_freq = dict(zip(unique, counts))
    
    # Build Huffman codec
    codec = HuffmanCodec.from_data(all_values)
    code_table = codec.get_code_table()
    
    # Calculate bits per symbol
    sym_bit_dict = {k: v[0] for k, v in code_table.items()}
    
    # Total bits after Huffman encoding
    total_huffman_bits = sum(freq * sym_bit_dict[num] for num, freq in num_freq.items())
    bits_per_param = total_huffman_bits / len(all_values)
    
    # Add overhead for min/scale (16 bits for float16)
    total_bits = total_huffman_bits + min_scale_len * 16
    total_bits_per_param = total_bits / len(all_values)
    
    return {
        'huffman_bits': total_huffman_bits,
        'overhead_bits': min_scale_len * 16,
        'total_bits': total_bits,
        'bits_per_param': bits_per_param,
        'total_bits_per_param': total_bits_per_param,
        'num_params': len(all_values),
        'num_unique_symbols': len(unique),
    }

def compute_bpp(total_bits: int, final_size: int, data_length: int) -> float:
    """
    Compute bits per pixel (BPP) exactly like HNeRV.
    
    This matches HNeRV's calculation:
        args.total_bpp = total_bits / args.final_size / args.full_data_length
    
    Args:
        total_bits: Total bits after quantization and Huffman coding
        final_size: Image/frame size (H * W * C) or (H * W) depending on use
        data_length: Number of frames/images
    
    Returns:
        Bits per pixel
    """
    return total_bits / final_size / data_length

class HypernetworkQuantizer:
    """
    A class to handle quantization of hypernetwork models for compression evaluation.
    
    This class follows HNeRV's quantization approach exactly.
    
    Usage:
        quantizer = HypernetworkQuantizer(model, quant_model_bit=8)
        
        # Get list of [original_model, quantized_model]
        model_list = quantizer.get_model_list()
        
        # Get quantized model only for evaluation
        quant_model = quantizer.get_quantized_model()
        
        # Get compression statistics
        stats = quantizer.get_compression_stats()
    """
    
    def __init__(self, 
                 model: nn.Module,
                 quant_model_bit: int = 8,
                 exclude_encoder: bool = False):
        """
        Initialize the quantizer.
        
        Args:
            model: The hypernetwork model to quantize
            quant_model_bit: Number of bits for model weight quantization
            exclude_encoder: Whether to exclude encoder weights from quantization
        """
        self.original_model = model
        self.quant_model_bit = quant_model_bit
        self.exclude_encoder = exclude_encoder
        
        self.model_list = None
        self.quant_checkpoint = None
        self._quantize()
    
    def _quantize(self):
        """Perform quantization on the model using HNeRV's quant_model function."""
        self.model_list, self.quant_checkpoint = quant_model(
            self.original_model,
            quant_model_bit=self.quant_model_bit,
            exclude_encoder=self.exclude_encoder
        )
    
    def get_model_list(self) -> List[nn.Module]:
        """Return [original_model, quantized_model] like HNeRV."""
        return self.model_list
    
    def get_quantized_model(self) -> nn.Module:
        """Return the model with dequantized weights for evaluation."""
        return self.model_list[1]
    
    def get_original_model(self) -> nn.Module:
        """Return the original unquantized model."""
        return self.model_list[0]
    
    def get_quant_checkpoint(self) -> Dict:
        """Return the quantized checkpoint dictionary."""
        return self.quant_checkpoint
    
    def get_compression_stats(self, use_huffman: bool = True,
                               final_size: int = None,
                               data_length: int = None) -> Dict:
        """
        Get comprehensive compression statistics.
        
        Args:
            use_huffman: Whether to compute Huffman encoding statistics
            final_size: Image/frame size (H*W or H*W*C) for BPP calculation
            data_length: Number of frames/images for BPP calculation
        
        Returns:
            Dictionary with compression statistics including:
            - bits_per_param: matches HNeRV's args.bits_per_param
            - total_bits_per_param: matches HNeRV's args.total_bits_per_param
            - total_bpp: matches HNeRV's args.total_bpp (if dimensions provided)
        """
        # Basic size statistics
        size_stats = compute_model_size(
            self.original_model, 
            self.quant_model_bit,
            self.exclude_encoder
        )
        
        stats = {
            'quant_bit': self.quant_model_bit,
            **size_stats
        }
        
        # Huffman encoding statistics
        if use_huffman and self.quant_checkpoint:
            huffman_stats = huffman_encode_checkpoint(self.quant_checkpoint)
            stats['huffman'] = huffman_stats
            stats['huffman_size_mb'] = huffman_stats['total_bits'] / 8 / 1024 / 1024
            stats['bits_per_param'] = huffman_stats['bits_per_param']
            stats['total_bits_per_param'] = huffman_stats['total_bits_per_param']
            stats['total_bits'] = huffman_stats['total_bits']
            
            if stats['huffman_size_mb'] > 0:
                stats['huffman_compression_ratio'] = size_stats['original_size_mb'] / stats['huffman_size_mb']
            else:
                stats['huffman_compression_ratio'] = 1.0
            
            # Compute BPP if dimensions provided (matching HNeRV's total_bpp)
            if final_size is not None and data_length is not None:
                stats['total_bpp'] = huffman_stats['total_bits'] / final_size / data_length
        
        return stats
    
    def save_quantized_checkpoint(self, path: str):
        """
        Save the quantized checkpoint to disk.
        
        Args:
            path: Path to save the checkpoint
        """
        checkpoint = {
            'quant_model_state_dict': self.get_quantized_model().state_dict(),
            'quant_checkpoint': self.quant_checkpoint,
            'quant_config': {
                'quant_model_bit': self.quant_model_bit,
                'exclude_encoder': self.exclude_encoder,
            }
        }
        torch.save(checkpoint, path)
    
    @classmethod
    def load_quantized_checkpoint(cls, path: str, model: nn.Module) -> 'HypernetworkQuantizer':
        """
        Load a quantized checkpoint.
        
        Args:
            path: Path to the saved checkpoint
            model: Model architecture to load weights into
        
        Returns:
            HypernetworkQuantizer instance
        """
        checkpoint = torch.load(path, map_location='cpu')
        
        quantizer = cls.__new__(cls)
        quantizer.original_model = model
        quantizer.quant_model_bit = checkpoint['quant_config']['quant_model_bit']
        quantizer.exclude_encoder = checkpoint['quant_config']['exclude_encoder']
        quantizer.quant_checkpoint = checkpoint['quant_checkpoint']
        
        quant_model = deepcopy(model)
        quant_model.load_state_dict(checkpoint['quant_model_state_dict'])
        quantizer.model_list = [model, quant_model]
        
        return quantizer
