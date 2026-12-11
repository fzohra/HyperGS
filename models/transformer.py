import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
from torch.utils.checkpoint import checkpoint

from models import register

class Attention(nn.Module):

    def __init__(self, dim, n_head, head_dim, dropout=0.):
        super().__init__()
        self.n_head = n_head
        inner_dim = n_head * head_dim
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        # self.scale = head_dim ** -0.5
        self.dropout = dropout
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, fr, to=None, attn_mask=None):
        if to is None:
            to = fr
        q = self.to_q(fr)
        k, v = self.to_kv(to).chunk(2, dim=-1)
        q, k, v = map(lambda t: einops.rearrange(t, 'b n (h d) -> b h n d', h=self.n_head), [q, k, v])

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = einops.rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class FeedForward(nn.Module):

    def __init__(self, dim, ff_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)



class PreNorm(nn.Module):

    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


@register('transformer_encoder')
class TransformerEncoder(nn.Module):

    def __init__(self, dim, depth, n_head, head_dim, ff_dim, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, n_head, head_dim, dropout=dropout)),
                PreNorm(dim, FeedForward(dim, ff_dim, dropout=dropout)),
            ]))

    def forward(self, x, attn_mask=None):
        for norm_attn, norm_ff in self.layers:
            x = x + norm_attn(x, attn_mask=attn_mask)
            x = x + norm_ff(x)
        return x

class AttentionSpectral(nn.Module):

    def __init__(self, dim, n_head, head_dim, dropout=0.):
        super().__init__()
        self.n_head = n_head
        inner_dim = n_head * head_dim
        self.to_q = nn.utils.spectral_norm(nn.Linear(dim, inner_dim, bias=False))
        self.to_kv = nn.utils.spectral_norm(nn.Linear(dim, inner_dim * 2, bias=False))
        self.dropout = dropout
        self.to_out = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(inner_dim, dim)),
            nn.Dropout(dropout),
        )

    def forward(self, fr, to=None):
        if to is None:
            to = fr
        q = self.to_q(fr)
        k, v = self.to_kv(to).chunk(2, dim=-1)
        q, k, v = map(lambda t: einops.rearrange(t, 'b n (h d) -> b h n d', h=self.n_head), [q, k, v])

        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = einops.rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class FeedForwardSpectral(nn.Module):

    def __init__(self, dim, ff_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(dim, ff_dim)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.utils.spectral_norm(nn.Linear(ff_dim, dim)),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

@register('transformer_encoder_spectral')
class TransformerEncoderSpectral(nn.Module):

    def __init__(self, dim, depth, n_head, head_dim, ff_dim, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, AttentionSpectral(dim, n_head, head_dim, dropout=dropout)),
                PreNorm(dim, FeedForwardSpectral(dim, ff_dim, dropout=dropout)),
            ]))

    def forward(self, x):
        for norm_attn, norm_ff in self.layers:
            x = x + norm_attn(x)
            x = x + norm_ff(x)
        return x


# ============================================================================
# RoPE-enhanced Attention and Transformer
# ============================================================================

class AttentionRoPE(nn.Module):
    """
    Multi-head attention with Rotary Position Embedding (RoPE).
    
    Uses efficient sin/cos implementation compatible with mixed precision training.
    """

    def __init__(self, dim, n_head, head_dim, dropout=0.):
        super().__init__()
        self.n_head = n_head
        self.head_dim = head_dim
        inner_dim = n_head * head_dim
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.dropout = dropout
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, fr, cos, sin, to=None, attn_mask=None):
        """
        Args:
            fr: input tensor (B, n_tokens, dim)
            cos: cosine frequencies (n_tokens, head_dim)
            sin: sine frequencies (n_tokens, head_dim)
            to: optional cross-attention target
            attn_mask: optional bool mask (1,1,1,S) True=attend, False=ignore
        """
        if to is None:
            to = fr
        q = self.to_q(fr)
        k, v = self.to_kv(to).chunk(2, dim=-1)
        q, k, v = map(lambda t: einops.rearrange(t, 'b n (h d) -> b h n d', h=self.n_head), [q, k, v])

        q, k = apply_rotary_emb(q, k, cos, sin)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = einops.rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class PreNormRoPE(nn.Module):
    """PreNorm wrapper that passes cos/sin to the attention layer."""

    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, cos, sin, **kwargs):
        return self.fn(self.norm(x), cos, sin, **kwargs)

def compute_rope_freqs_2d(head_dim: int, grid_h: int, grid_w: int, theta: float = 10000.0,
                          train_grid_h: int = None, train_grid_w: int = None):
    """
    Compute 2D RoPE cos/sin frequencies for image patches.
    
    Splits head_dim in half: first half for y-position, second half for x-position.
    Returns cos and sin tensors separately for efficient computation.
    
    Args:
        head_dim: dimension per head (must be divisible by 4 for 2D split)
        grid_h: number of patches in height
        grid_w: number of patches in width
        theta: base for frequency computation
        train_grid_h: training grid height for Position Interpolation.
                      When set and grid_h > train_grid_h, positions are scaled
                      into [0, train_grid_h-1] to avoid extrapolation.
        train_grid_w: same for width.
    
    Returns:
        cos, sin: (grid_h * grid_w, head_dim) tensors (already repeated for pairs)
    """
    assert head_dim % 4 == 0, f"head_dim must be divisible by 4 for 2D RoPE, got {head_dim}"
    
    dim_half = head_dim // 2
    dim_quarter = head_dim // 4
    
    # Frequency bases for y and x dimensions
    freqs_y = 1.0 / (theta ** (torch.arange(0, dim_quarter).float() * 2 / dim_half))
    freqs_x = 1.0 / (theta ** (torch.arange(0, dim_quarter).float() * 2 / dim_half))
    
    # Create position grids — with Position Interpolation when grid > training grid
    y_pos = torch.arange(grid_h).float()
    x_pos = torch.arange(grid_w).float()
    if train_grid_h is not None and grid_h > train_grid_h:
        y_pos = y_pos * (train_grid_h - 1) / (grid_h - 1)
    if train_grid_w is not None and grid_w > train_grid_w:
        x_pos = x_pos * (train_grid_w - 1) / (grid_w - 1)
    
    # Compute angles for each position
    angles_y = torch.outer(y_pos, freqs_y)  # (grid_h, dim_quarter)
    angles_x = torch.outer(x_pos, freqs_x)  # (grid_w, dim_quarter)
    
    # Expand to full grid
    angles_y = angles_y.unsqueeze(1).expand(-1, grid_w, -1)  # (grid_h, grid_w, dim_quarter)
    angles_x = angles_x.unsqueeze(0).expand(grid_h, -1, -1)  # (grid_h, grid_w, dim_quarter)
    
    # Concatenate y and x angles
    angles = torch.cat([angles_y, angles_x], dim=-1)  # (grid_h, grid_w, dim_half)
    angles = angles.reshape(grid_h * grid_w, dim_half)  # (n_patches, dim_half)
    
    # Repeat each angle for the pair (cos applies to even, sin to odd indices)
    # [θ0, θ1, ...] -> [θ0, θ0, θ1, θ1, ...]
    angles = angles.repeat_interleave(2, dim=-1)  # (n_patches, head_dim)
    
    return torch.cos(angles), torch.sin(angles)


def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """
    Apply rotary embeddings to query and key tensors using efficient sin/cos method.
    
    Args:
        xq: query tensor (B, n_head, n_tokens, head_dim)
        xk: key tensor (B, n_head, n_tokens, head_dim)
        cos: cosine frequencies (n_tokens, head_dim)
        sin: sine frequencies (n_tokens, head_dim)
    
    Returns:
        xq_out, xk_out: rotated query and key tensors
    """
    # Expand cos/sin for broadcasting: (n_tokens, head_dim) -> (1, 1, n_tokens, head_dim)
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    
    # Rotate pairs: for each pair (x0, x1), compute:
    # (x0 * cos - x1 * sin, x0 * sin + x1 * cos)
    def rotate(x):
        # Split into pairs and rotate
        x1 = x[..., ::2]   # even indices
        x2 = x[..., 1::2]  # odd indices
        
        cos_half = cos[..., ::2]
        sin_half = sin[..., ::2]
        
        # Rotated pairs
        r1 = x1 * cos_half - x2 * sin_half
        r2 = x1 * sin_half + x2 * cos_half
        
        # Interleave back
        return torch.stack([r1, r2], dim=-1).flatten(-2)
    
    return rotate(xq), rotate(xk)


@register('transformer_encoder_rope')
class TransformerEncoderRoPE(nn.Module):
    """
    Transformer Encoder with 2D Rotary Position Embedding (RoPE).
    
    Designed for image-based tasks where input tokens come from a 2D grid of patches.
    Supports additional weight tokens (wtokens) that are appended after the grid tokens.
    
    Uses efficient sin/cos implementation (no complex numbers) for better performance
    and compatibility with mixed precision training.
    
    Args:
        dim: model dimension
        depth: number of transformer layers
        n_head: number of attention heads
        head_dim: dimension per head (must be divisible by 4 for 2D RoPE)
        ff_dim: feedforward hidden dimension
        grid_size: (H, W) tuple for the patch grid
        n_wtokens: number of weight tokens to support (appended after grid tokens)
        rope_on_wtokens: how to apply RoPE to weight tokens
            - False or 'none': no rotation (identity), position-agnostic wtokens
            - 'center': all wtokens at grid center position (grid_h/2, grid_w/2)
            - 'spread': spread wtokens across a virtual 2D grid (sqrt(n_wtokens) x sqrt(n_wtokens))
        theta: RoPE frequency base (default 10000.0)
        dropout: dropout rate
        use_compile: whether to use torch.compile for speedup (default False)
    """

    def __init__(self, dim, depth, n_head, head_dim, ff_dim, grid_size, 
                 n_wtokens=0, rope_on_wtokens=False, theta=10000.0, dropout=0.,
                 use_compile=False, gradient_checkpointing=False):
        super().__init__()
        self.n_head = n_head
        self.head_dim = head_dim
        self.n_wtokens = n_wtokens
        self.rope_on_wtokens = rope_on_wtokens
        self.gradient_checkpointing = gradient_checkpointing
        
        self.grid_h, self.grid_w = grid_size
        self.n_patches = self.grid_h * self.grid_w
        self.n_tokens = self.n_patches + n_wtokens
        
        # Build transformer layers
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNormRoPE(dim, AttentionRoPE(dim, n_head, head_dim, dropout=dropout)),
                PreNorm(dim, FeedForward(dim, ff_dim, dropout=dropout)),
            ]))
        
        # Precompute RoPE cos/sin for the grid (2D positional encoding)
        cos_grid, sin_grid = compute_rope_freqs_2d(head_dim, self.grid_h, self.grid_w, theta=theta)
        
        # Handle weight tokens with CONSISTENT 2D coordinate system
        if n_wtokens > 0:
            cos_wtoken, sin_wtoken = self._compute_wtoken_freqs(
                n_wtokens, head_dim, theta, rope_on_wtokens
            )
            cos_full = torch.cat([cos_grid, cos_wtoken], dim=0)
            sin_full = torch.cat([sin_grid, sin_wtoken], dim=0)
        else:
            cos_full = cos_grid
            sin_full = sin_grid
        
        # Register as buffers (moves with model to GPU, saved in state_dict)
        self.register_buffer('rope_cos', cos_full)
        self.register_buffer('rope_sin', sin_full)
        
        self.use_compile = use_compile
        if use_compile:
            print(f"[TransformerEncoderRoPE] Using torch.compile for speedup")
            # Compile the forward method with reduce-overhead mode for best speedup
            self._compiled_forward = torch.compile(
                self._forward_impl, 
                mode='reduce-overhead',  # Best for repeated execution
                fullgraph=False,  # Allow graph breaks for compatibility
            )
    
    def _compute_wtoken_freqs(self, n_wtokens, head_dim, theta, mode):
        """
        Compute RoPE cos/sin for weight tokens using 2D coordinates
        consistent with the grid coordinate system.
        
        Returns:
            cos, sin: (n_wtokens, head_dim) tensors
        """
        dim_half = head_dim // 2
        dim_quarter = head_dim // 4
        
        # Frequency bases (same as grid)
        freqs_y_base = 1.0 / (theta ** (torch.arange(0, dim_quarter).float() * 2 / dim_half))
        freqs_x_base = 1.0 / (theta ** (torch.arange(0, dim_quarter).float() * 2 / dim_half))
        
        if mode is False or mode == 'none' or mode is None:
            # No rotation: identity (cos=1, sin=0)
            # Wtokens are position-agnostic
            cos = torch.ones(n_wtokens, head_dim)
            sin = torch.zeros(n_wtokens, head_dim)
            return cos, sin
        
        elif mode == 'center' or mode is True:
            # All wtokens at grid center: (grid_h/2, grid_w/2)
            center_y = self.grid_h / 2.0
            center_x = self.grid_w / 2.0
            
            angles_y = center_y * freqs_y_base  # (dim_quarter,)
            angles_x = center_x * freqs_x_base  # (dim_quarter,)
            angles = torch.cat([angles_y, angles_x], dim=0)  # (dim_half,)
            
            # Repeat for pairs and expand to all wtokens
            angles = angles.repeat_interleave(2)  # (head_dim,)
            angles = angles.unsqueeze(0).expand(n_wtokens, -1)  # (n_wtokens, head_dim)
            
            return torch.cos(angles), torch.sin(angles)
        
        elif mode == 'spread':
            # Spread wtokens across a virtual 2D grid
            import math
            wtoken_grid_size = int(math.ceil(math.sqrt(n_wtokens)))
            
            y_positions = torch.linspace(0, self.grid_h - 1, wtoken_grid_size)
            x_positions = torch.linspace(0, self.grid_w - 1, wtoken_grid_size)
            
            yy, xx = torch.meshgrid(y_positions, x_positions, indexing='ij')
            yy = yy.flatten()[:n_wtokens]
            xx = xx.flatten()[:n_wtokens]
            
            angles_y = torch.outer(yy, freqs_y_base)  # (n_wtokens, dim_quarter)
            angles_x = torch.outer(xx, freqs_x_base)  # (n_wtokens, dim_quarter)
            angles = torch.cat([angles_y, angles_x], dim=-1)  # (n_wtokens, dim_half)
            angles = angles.repeat_interleave(2, dim=-1)  # (n_wtokens, head_dim)
            
            return torch.cos(angles), torch.sin(angles)
        
        else:
            raise ValueError(f"Invalid rope_on_wtokens mode: {mode}. "
                           f"Use False/'none', True/'center', or 'spread'")

    def _forward_impl(self, x, cos, sin, attn_mask=None):
        """Core forward implementation (can be compiled)."""
        for norm_attn_rope, norm_ff in self.layers:
            if self.gradient_checkpointing:
                _mask = attn_mask
                def layer_fn(x, cos, sin):
                    x = x + norm_attn_rope(x, cos, sin, attn_mask=_mask)
                    x = x + norm_ff(x)
                    return x
                
                x = checkpoint(layer_fn, x, cos, sin, use_reentrant=False)
            else:
                x = x + norm_attn_rope(x, cos, sin, attn_mask=attn_mask)
                x = x + norm_ff(x)
        return x
    
    def forward(self, x, attn_mask=None):
        """
        Args:
            x: input tensor (B, n_tokens, dim) where n_tokens = n_patches + n_wtokens
            attn_mask: optional bool mask (1,1,1,S) True=attend, False=ignore
        
        Returns:
            output tensor (B, n_tokens, dim)
        """
        n_tokens = x.shape[1]
        if n_tokens != self.rope_cos.shape[0]:
            raise ValueError(f"Input tensor has {n_tokens} tokens, but expected {self.rope_cos.shape[0]}")
        
        if self.use_compile:
            return self._compiled_forward(x, self.rope_cos, self.rope_sin)
        else:
            return self._forward_impl(x, self.rope_cos, self.rope_sin, attn_mask=attn_mask)


# ============================================================================
# 3D RoPE for Spatio-Temporal Video Sequences
# ============================================================================

def compute_rope_freqs_3d(head_dim: int, grid_t: int, grid_h: int, grid_w: int, theta: float = 10000.0):
    """
    Compute 3D RoPE cos/sin frequencies for video patches (time, height, width).
    
    Splits head_dim into 3 parts: first third for time, second for height, third for width.
    Each axis gets head_dim/3 dimensions for rotation.
    
    Args:
        head_dim: dimension per head (must be divisible by 6 for 3D split with pairs)
        grid_t: number of frames (time)
        grid_h: number of patches in height
        grid_w: number of patches in width
        theta: base for frequency computation
    
    Returns:
        cos, sin: (grid_t * grid_h * grid_w, head_dim) tensors
    """
    assert head_dim % 6 == 0, f"head_dim must be divisible by 6 for 3D RoPE, got {head_dim}"
    
    # Split head_dim into 3 equal parts for T, H, W
    dim_per_axis = head_dim // 3
    dim_half_axis = dim_per_axis // 2  # For interleaved pairs
    
    # Frequency bases for each axis (same formula as 1D/2D RoPE)
    freqs_t = 1.0 / (theta ** (torch.arange(0, dim_half_axis).float() * 2 / dim_per_axis))
    freqs_h = 1.0 / (theta ** (torch.arange(0, dim_half_axis).float() * 2 / dim_per_axis))
    freqs_w = 1.0 / (theta ** (torch.arange(0, dim_half_axis).float() * 2 / dim_per_axis))
    
    # Create position grids
    t_pos = torch.arange(grid_t).float()
    h_pos = torch.arange(grid_h).float()
    w_pos = torch.arange(grid_w).float()
    
    # Compute angles for each position along each axis
    angles_t = torch.outer(t_pos, freqs_t)  # (T, dim_half_axis)
    angles_h = torch.outer(h_pos, freqs_h)  # (H, dim_half_axis)
    angles_w = torch.outer(w_pos, freqs_w)  # (W, dim_half_axis)
    
    # Expand to full 3D grid: need (T, H, W, dim_half_axis) for each axis
    # Time: same for all spatial positions within a frame
    angles_t = angles_t.view(grid_t, 1, 1, dim_half_axis).expand(-1, grid_h, grid_w, -1)
    # Height: same for all widths and times, varies with h
    angles_h = angles_h.view(1, grid_h, 1, dim_half_axis).expand(grid_t, -1, grid_w, -1)
    # Width: same for all heights and times, varies with w
    angles_w = angles_w.view(1, 1, grid_w, dim_half_axis).expand(grid_t, grid_h, -1, -1)
    
    # Concatenate angles for all three axes: (T, H, W, dim_half_axis * 3)
    angles = torch.cat([angles_t, angles_h, angles_w], dim=-1)
    
    # Flatten spatial dimensions: (T, H, W, dim_half * 3) -> (T*H*W, dim_half * 3)
    angles = angles.reshape(grid_t * grid_h * grid_w, dim_half_axis * 3)
    
    # Repeat each angle for the pair (interleave): dim_half*3 -> head_dim
    # [θ0, θ1, ...] -> [θ0, θ0, θ1, θ1, ...]
    angles = angles.repeat_interleave(2, dim=-1)  # (n_tokens, head_dim)
    
    return torch.cos(angles), torch.sin(angles)


@register('transformer_encoder_rope_3d')
class TransformerEncoderRoPE3D(nn.Module):
    """
    Transformer Encoder with 3D Rotary Position Embedding (RoPE) for video.
    
    Designed for spatio-temporal sequences where input tokens come from a 3D grid
    of (time, height, width). Encodes relative positions in all three dimensions.
    
    Uses efficient sin/cos implementation compatible with mixed precision training.
    
    Args:
        dim: model dimension
        depth: number of transformer layers
        n_head: number of attention heads
        head_dim: dimension per head (must be divisible by 6 for 3D RoPE)
        ff_dim: feedforward hidden dimension
        grid_size: (T, H, W) tuple for the spatio-temporal grid
        n_wtokens: number of weight tokens to support (appended after grid tokens)
        rope_on_wtokens: how to apply RoPE to weight tokens
            - False or 'none': no rotation (identity), position-agnostic wtokens
            - 'center': all wtokens at grid center position
        theta: RoPE frequency base (default 10000.0)
        dropout: dropout rate
        gradient_checkpointing: enable gradient checkpointing to save memory
    """

    def __init__(self, dim, depth, n_head, head_dim, ff_dim, grid_size, 
                 n_wtokens=0, rope_on_wtokens=False, theta=10000.0, dropout=0.,
                 gradient_checkpointing=False):
        super().__init__()
        self.n_head = n_head
        self.head_dim = head_dim
        self.n_wtokens = n_wtokens
        self.rope_on_wtokens = rope_on_wtokens
        self.gradient_checkpointing = gradient_checkpointing
        
        self.grid_t, self.grid_h, self.grid_w = grid_size
        self.n_patches = self.grid_t * self.grid_h * self.grid_w
        self.n_tokens = self.n_patches + n_wtokens
        
        # Build transformer layers (reuse existing RoPE attention)
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNormRoPE(dim, AttentionRoPE(dim, n_head, head_dim, dropout=dropout)),
                PreNorm(dim, FeedForward(dim, ff_dim, dropout=dropout)),
            ]))
        
        # Precompute 3D RoPE cos/sin for the spatio-temporal grid
        cos_grid, sin_grid = compute_rope_freqs_3d(
            head_dim, self.grid_t, self.grid_h, self.grid_w, theta=theta
        )
        
        # Handle weight tokens
        if n_wtokens > 0:
            cos_wtoken, sin_wtoken = self._compute_wtoken_freqs_3d(
                n_wtokens, head_dim, theta, rope_on_wtokens
            )
            cos_full = torch.cat([cos_grid, cos_wtoken], dim=0)
            sin_full = torch.cat([sin_grid, sin_wtoken], dim=0)
        else:
            cos_full = cos_grid
            sin_full = sin_grid
        
        # Register as buffers
        self.register_buffer('rope_cos', cos_full)
        self.register_buffer('rope_sin', sin_full)
    
    def _compute_wtoken_freqs_3d(self, n_wtokens, head_dim, theta, mode):
        """Compute RoPE cos/sin for weight tokens in 3D setting."""
        dim_per_axis = head_dim // 3
        dim_half_axis = dim_per_axis // 2
        
        # Frequency bases
        freqs_t = 1.0 / (theta ** (torch.arange(0, dim_half_axis).float() * 2 / dim_per_axis))
        freqs_h = 1.0 / (theta ** (torch.arange(0, dim_half_axis).float() * 2 / dim_per_axis))
        freqs_w = 1.0 / (theta ** (torch.arange(0, dim_half_axis).float() * 2 / dim_per_axis))
        
        if mode is False or mode == 'none' or mode is None:
            # No rotation: identity (cos=1, sin=0)
            cos = torch.ones(n_wtokens, head_dim)
            sin = torch.zeros(n_wtokens, head_dim)
            return cos, sin
        
        elif mode == 'center' or mode is True:
            # All wtokens at grid center: (T/2, H/2, W/2)
            center_t = self.grid_t / 2.0
            center_h = self.grid_h / 2.0
            center_w = self.grid_w / 2.0
            
            angles_t = center_t * freqs_t
            angles_h = center_h * freqs_h
            angles_w = center_w * freqs_w
            angles = torch.cat([angles_t, angles_h, angles_w], dim=0)  # (dim_half * 3,)
            
            # Repeat for pairs and expand to all wtokens
            angles = angles.repeat_interleave(2)  # (head_dim,)
            angles = angles.unsqueeze(0).expand(n_wtokens, -1)  # (n_wtokens, head_dim)
            
            return torch.cos(angles), torch.sin(angles)
        
        else:
            raise ValueError(f"Invalid rope_on_wtokens mode: {mode}")

    def _forward_impl(self, x, cos, sin, attn_mask=None):
        """Core forward implementation."""
        for norm_attn_rope, norm_ff in self.layers:
            if self.gradient_checkpointing and self.training:
                _mask = attn_mask
                def layer_fn(x, cos, sin):
                    x = x + norm_attn_rope(x, cos, sin, attn_mask=_mask)
                    x = x + norm_ff(x)
                    return x
                x = checkpoint(layer_fn, x, cos, sin, use_reentrant=False)
            else:
                x = x + norm_attn_rope(x, cos, sin, attn_mask=attn_mask)
                x = x + norm_ff(x)
        return x
    
    def forward(self, x, attn_mask=None):
        """
        Args:
            x: input tensor (B, n_tokens, dim) where n_tokens = T*H*W + n_wtokens
            attn_mask: optional bool mask (1,1,1,S) True=attend, False=ignore
        
        Returns:
            output tensor (B, n_tokens, dim)
        """
        n_tokens = x.shape[1]
        if n_tokens != self.rope_cos.shape[0]:
            raise ValueError(f"Input has {n_tokens} tokens, expected {self.rope_cos.shape[0]}")
        
        return self._forward_impl(x, self.rope_cos, self.rope_sin, attn_mask=attn_mask)


# ============================================================================
# Factorized Spatio-Temporal Attention with RoPE
# ============================================================================

def compute_rope_freqs_1d(head_dim: int, seq_len: int, theta: float = 10000.0,
                          train_seq_len: int = None):
    """Compute 1D RoPE frequencies for temporal attention.

    When train_seq_len is given and seq_len > train_seq_len, positions are
    linearly scaled into [0, train_seq_len-1] (Position Interpolation)
    so that all relative distances stay within the training range.
    """
    dim_half = head_dim // 2
    freqs = 1.0 / (theta ** (torch.arange(0, dim_half).float() * 2 / head_dim))
    positions = torch.arange(seq_len).float()
    if train_seq_len is not None and seq_len > train_seq_len:
        positions = positions * (train_seq_len - 1) / (seq_len - 1)
    angles = torch.outer(positions, freqs)  # (seq_len, dim_half)
    angles = angles.repeat_interleave(2, dim=-1)  # (seq_len, head_dim)
    return torch.cos(angles), torch.sin(angles)


@register('transformer_encoder_factorized_st')
class TransformerEncoderFactorizedST(nn.Module):
    """
    Factorized Spatio-Temporal Transformer with RoPE.
    
    Instead of full O((T*H*W)²) attention, uses factorized attention:
    1. Spatial attention within each frame: O(T * (H*W)²) with 2D RoPE
    2. Temporal attention across frames: O(H*W * T²) with 1D RoPE
    
    This is MUCH more memory efficient:
    - Full attention: 2048² = 4.2M attention scores
    - Factorized: 8×256² + 256×8² = 524K + 16K = 540K (8× less memory!)
    
    Each layer does: spatial_attn -> temporal_attn -> feedforward
    
    Args:
        dim: model dimension
        depth: number of transformer layers
        n_head: number of attention heads
        head_dim: dimension per head (must be divisible by 4 for 2D RoPE)
        ff_dim: feedforward hidden dimension
        grid_size: (T, H, W) tuple for the spatio-temporal grid
        theta: RoPE frequency base (default 10000.0)
        dropout: dropout rate
    """

    def __init__(self, dim, depth, n_head, head_dim, ff_dim, grid_size,
                 theta=10000.0, dropout=0., temporal_window_size=None):
        super().__init__()
        self.n_head = n_head
        self.head_dim = head_dim
        self.dim = dim
        self.theta = theta
        
        self.grid_t, self.grid_h, self.grid_w = grid_size
        self.n_spatial = self.grid_h * self.grid_w  # patches per frame
        self.n_temporal = self.grid_t  # number of frames
        
        # Windowed temporal attention: restrict attention to non-overlapping
        # windows of temporal_window_size frames (e.g., 2 means pairs of
        # adjacent frames attend to each other independently).
        # None means full temporal attention across all T frames.
        if temporal_window_size is not None:
            assert self.grid_t % temporal_window_size == 0, (
                f"temporal_window_size ({temporal_window_size}) must evenly divide "
                f"the number of frames T ({self.grid_t})"
            )
        self.temporal_window_size = temporal_window_size or self.grid_t
        self.num_temporal_windows = self.grid_t // self.temporal_window_size
        
        # Build layers: each layer has spatial attn, temporal attn, and FFN
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(nn.ModuleDict({
                'spatial_attn': PreNormRoPE(dim, AttentionRoPE(dim, n_head, head_dim, dropout=dropout)),
                'temporal_attn': PreNormRoPE(dim, AttentionRoPE(dim, n_head, head_dim, dropout=dropout)),
                'ffn': PreNorm(dim, FeedForward(dim, ff_dim, dropout=dropout)),
            }))
        
        # Precompute 2D RoPE for spatial attention (H, W)
        cos_spatial, sin_spatial = compute_rope_freqs_2d(
            head_dim, self.grid_h, self.grid_w, theta=theta
        )
        self.register_buffer('spatial_cos', cos_spatial)
        self.register_buffer('spatial_sin', sin_spatial)
        
        # Precompute 1D RoPE for temporal attention
        # When using windowed attention, positions are local within each window
        cos_temporal, sin_temporal = compute_rope_freqs_1d(
            head_dim, self.temporal_window_size, theta=theta
        )
        self.register_buffer('temporal_cos', cos_temporal)
        self.register_buffer('temporal_sin', sin_temporal)

    def _get_rope(self, T, H_p, W_p):
        """Return (spatial_cos, spatial_sin, temporal_cos, temporal_sin).

        Uses pre-computed buffers when the grid matches training size,
        otherwise recomputes with Position Interpolation so that all
        positions stay within the training range.
        """
        if H_p == self.grid_h and W_p == self.grid_w:
            s_cos, s_sin = self.spatial_cos, self.spatial_sin
        else:
            s_cos, s_sin = compute_rope_freqs_2d(
                self.head_dim, H_p, W_p, theta=self.theta,
                train_grid_h=self.grid_h, train_grid_w=self.grid_w)
            s_cos = s_cos.to(self.spatial_cos.device)
            s_sin = s_sin.to(self.spatial_sin.device)

        W_t = self.temporal_window_size
        if T == self.grid_t:
            t_cos, t_sin = self.temporal_cos, self.temporal_sin
        else:
            W_t = min(W_t, T)
            t_cos, t_sin = compute_rope_freqs_1d(
                self.head_dim, W_t, theta=self.theta,
                train_seq_len=self.temporal_window_size)
            t_cos = t_cos.to(self.temporal_cos.device)
            t_sin = t_sin.to(self.temporal_sin.device)

        return s_cos, s_sin, t_cos, t_sin, W_t

    def forward(self, x, grid_override=None, spatial_attn_mask=None):
        """
        Args:
            x: input tensor (B, T*H*W, dim)
            grid_override: optional (T, H_p, W_p) tuple to override grid dims
                           for higher-resolution encoding.
            spatial_attn_mask: optional bool mask (1,1,1,H*W) for spatial
                attention. True=attend, False=ignore.  Applied only to
                spatial attention; temporal attention is left unmasked.
        
        Returns:
            output tensor (B, T*H*W, dim)
        """
        B = x.shape[0]
        if grid_override is not None:
            T, H, W = grid_override
        else:
            T, H, W = self.grid_t, self.grid_h, self.grid_w

        s_cos, s_sin, t_cos, t_sin, W_t = self._get_rope(T, H, W)
        n_win = T // W_t
        
        for layer in self.layers:
            # ===== SPATIAL ATTENTION (within each frame) =====
            x_spatial = x.view(B, T, H * W, self.dim)
            x_spatial = x_spatial.reshape(B * T, H * W, self.dim)
            x_spatial = x_spatial + layer['spatial_attn'](
                x_spatial, s_cos, s_sin, attn_mask=spatial_attn_mask)
            x_spatial = x_spatial.view(B, T, H * W, self.dim)
            
            # ===== TEMPORAL ATTENTION (across frames, windowed) =====
            # No mask here: same patches are masked in every frame, so after
            # spatial attention masked positions already carry visible context.
            x_temporal = x_spatial.permute(0, 2, 1, 3)  # (B, H*W, T, dim)
            x_temporal = x_temporal.reshape(B * H * W, T, self.dim)
            x_temporal = x_temporal.view(B * H * W, n_win, W_t, self.dim)
            x_temporal = x_temporal.reshape(B * H * W * n_win, W_t, self.dim)
            x_temporal = x_temporal + layer['temporal_attn'](x_temporal, t_cos, t_sin)
            x_temporal = x_temporal.view(B * H * W, n_win, W_t, self.dim)
            x_temporal = x_temporal.view(B, H * W, T, self.dim)
            x_temporal = x_temporal.permute(0, 2, 1, 3)  # (B, T, H*W, dim)
            x = x_temporal.reshape(B, T * H * W, self.dim)
            
            # ===== FEEDFORWARD =====
            x = x + layer['ffn'](x)
        
        return x


# ============================================================================
# Cross-Attention Decoder for v4 Architecture
# ============================================================================

@register('transformer_encoder_spatial_only')
class TransformerEncoderSpatialOnly(nn.Module):
    """
    Spatial-Only Transformer (NO temporal attention).
    
    Ablation baseline for TransformerEncoderFactorizedST: uses the same spatial
    attention with 2D RoPE but completely removes temporal attention layers.
    Each layer: spatial_attn -> feedforward (no temporal_attn).
    
    This isolates the contribution of temporal attention by keeping the same
    parameter count via doubled FFN width to match compute budget.
    """

    def __init__(self, dim, depth, n_head, head_dim, ff_dim, grid_size,
                 theta=10000.0, dropout=0., temporal_window_size=None):
        super().__init__()
        self.n_head = n_head
        self.head_dim = head_dim
        self.dim = dim
        self.theta = theta
        
        self.grid_t, self.grid_h, self.grid_w = grid_size
        self.n_spatial = self.grid_h * self.grid_w
        
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(nn.ModuleDict({
                'spatial_attn': PreNormRoPE(dim, AttentionRoPE(dim, n_head, head_dim, dropout=dropout)),
                'ffn': PreNorm(dim, FeedForward(dim, ff_dim, dropout=dropout)),
            }))
        
        cos_spatial, sin_spatial = compute_rope_freqs_2d(
            head_dim, self.grid_h, self.grid_w, theta=theta
        )
        self.register_buffer('spatial_cos', cos_spatial)
        self.register_buffer('spatial_sin', sin_spatial)

    def forward(self, x, grid_override=None, spatial_attn_mask=None):
        """
        Args:
            x: (B, T*H*W, dim)
            grid_override: optional (T, H_p, W_p) tuple for dynamic resolution.
            spatial_attn_mask: optional bool mask (1,1,1,H*W) True=attend.
        Returns:
            (B, T*H*W, dim)
        """
        B = x.shape[0]
        if grid_override is not None:
            T, H, W = grid_override
        else:
            T, H, W = self.grid_t, self.grid_h, self.grid_w

        if H == self.grid_h and W == self.grid_w:
            s_cos, s_sin = self.spatial_cos, self.spatial_sin
        else:
            s_cos, s_sin = compute_rope_freqs_2d(
                self.head_dim, H, W, theta=self.theta,
                train_grid_h=self.grid_h, train_grid_w=self.grid_w)
            s_cos = s_cos.to(self.spatial_cos.device)
            s_sin = s_sin.to(self.spatial_sin.device)
        
        for layer in self.layers:
            x_spatial = x.view(B, T, H * W, self.dim)
            x_spatial = x_spatial.reshape(B * T, H * W, self.dim)
            x_spatial = x_spatial + layer['spatial_attn'](
                x_spatial, s_cos, s_sin, attn_mask=spatial_attn_mask)
            x = x_spatial.view(B, T, H * W, self.dim).reshape(B, T * H * W, self.dim)
            
            x = x + layer['ffn'](x)
        
        return x


class CrossAttention(nn.Module):
    """Cross-attention module where queries attend to separate key-value pairs."""
    
    def __init__(self, dim, n_head, head_dim, dropout=0.):
        super().__init__()
        self.n_head = n_head
        self.head_dim = head_dim
        inner_dim = n_head * head_dim
        
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.dropout = dropout
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )
    
    def forward(self, query, key_value):
        """
        Args:
            query: (B, N_q, dim) - query tokens
            key_value: (B, N_kv, dim) - key-value tokens
        Returns:
            (B, N_q, dim)
        """
        q = self.to_q(query)
        k = self.to_k(key_value)
        v = self.to_v(key_value)
        
        q, k, v = map(
            lambda t: einops.rearrange(t, 'b n (h d) -> b h n d', h=self.n_head),
            [q, k, v]
        )
        
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = einops.rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class PreNormCrossAttention(nn.Module):
    """Pre-norm wrapper for cross-attention."""
    
    def __init__(self, dim, cross_attn):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = cross_attn
    
    def forward(self, query, key_value):
        return self.cross_attn(self.norm_q(query), self.norm_kv(key_value))


@register('cross_attention_decoder')
class CrossAttentionDecoder(nn.Module):
    """
    Cross-Attention Decoder for video Gaussian prediction.
    
    Key insight: Weight tokens (wtokens) cross-attend to ALL encoder features,
    allowing them to access information from any frame. This enables:
    1. Per-frame reconstruction (attend to current frame patches)
    2. Temporal coherence (attend to neighboring frame patches)
    3. Learned attention patterns (model decides when temporal context helps)
    
    Architecture per layer:
    1. Cross-attention: wtokens query encoder features (all frames)
    2. Self-attention: wtokens interact with each other
    3. Feedforward
    
    Args:
        dim: model dimension
        depth: number of decoder layers
        n_head: number of attention heads
        head_dim: dimension per head
        ff_dim: feedforward hidden dimension
        dropout: dropout rate
    """
    
    def __init__(self, dim, depth, n_head, head_dim, ff_dim, dropout=0.):
        super().__init__()
        self.dim = dim
        self.depth = depth
        
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(nn.ModuleDict({
                # Cross-attention: wtokens query encoder features
                'cross_attn': PreNormCrossAttention(
                    dim, CrossAttention(dim, n_head, head_dim, dropout=dropout)
                ),
                # Self-attention: wtokens interact with each other
                'self_attn': PreNorm(dim, Attention(dim, n_head, head_dim, dropout=dropout)),
                # Feedforward
                'ffn': PreNorm(dim, FeedForward(dim, ff_dim, dropout=dropout)),
            }))
    
    def forward(self, wtokens, encoder_features):
        """
        Args:
            wtokens: (B*T, N, dim) - weight tokens for each frame
            encoder_features: (B*T, P, dim) - encoder output for each frame
                             OR (B, T*P, dim) - full encoder output (will be expanded)
        
        Returns:
            (B*T, N, dim) - transformed weight tokens
        """
        x = wtokens
        
        for layer in self.layers:
            # Cross-attention: wtokens attend to encoder features
            x = x + layer['cross_attn'](x, encoder_features)
            # Self-attention: wtokens interact
            x = x + layer['self_attn'](x)
            # Feedforward
            x = x + layer['ffn'](x)
        
        return x


class CrossAttentionEfficient(nn.Module):
    """Memory-efficient cross-attention where queries attend to shared key-values."""
    
    def __init__(self, dim, n_head, head_dim, dropout=0.):
        super().__init__()
        self.n_head = n_head
        self.head_dim = head_dim
        inner_dim = n_head * head_dim
        
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.dropout = dropout
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )
    
    def forward(self, query, key_value, B, T, N):
        """
        Args:
            query: (B, T, N, dim) - queries reshaped from (B*T, N, dim)
            key_value: (B, T*P, dim) - shared key-values (NOT expanded)
        """
        # Project
        q = self.to_q(query)  # (B, T, N, inner_dim)
        k = self.to_k(key_value)  # (B, T*P, inner_dim)
        v = self.to_v(key_value)
        
        # Reshape to heads and flatten queries
        q = einops.rearrange(q, 'b t n (h d) -> b h (t n) d', h=self.n_head)  # (B, h, T*N, d)
        k = einops.rearrange(k, 'b tp (h d) -> b h tp d', h=self.n_head)  # (B, h, T*P, d)
        v = einops.rearrange(v, 'b tp (h d) -> b h tp d', h=self.n_head)
        
        # Attention: all T*N queries attend to same T*P keys
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
        )
        
        # Reshape back: (B, h, T*N, d) -> (B*T, N, inner_dim)
        out = einops.rearrange(out, 'b h (t n) d -> (b t) n (h d)', t=T, n=N)
        return self.to_out(out)


@register('cross_attention_decoder_temporal')
class CrossAttentionDecoderTemporal(nn.Module):
    """
    Cross-Attention Decoder with access to ALL frames' features (Memory-Efficient).
    
    Key innovation: wtokens for frame t can attend to patches from ALL frames.
    
    Memory optimization: Encoder features (B, T*P, dim) are NOT expanded.
    Queries are reshaped so all T frames' queries attend to shared K,V.
    
    Uses learned frame position embeddings to differentiate queries per frame.
    
    Args:
        dim: model dimension
        depth: number of decoder layers
        n_head: number of attention heads
        head_dim: dimension per head
        ff_dim: feedforward hidden dimension
        num_frames: number of frames T
        dropout: dropout rate
        use_self_attn: if False, uses Perceiver-style cross-attn → FFN only (default True)
    """
    
    def __init__(self, dim, depth, n_head, head_dim, ff_dim, num_frames, dropout=0.,
                 use_self_attn=True):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.num_frames = num_frames
        self.use_self_attn = use_self_attn
        
        # Learnable frame position embeddings for wtokens
        self.frame_pos_embed = nn.Parameter(torch.randn(num_frames, 1, dim) * 0.02)
        
        # Shared encoder norm
        self.encoder_norm = nn.LayerNorm(dim)
        
        self.layers = nn.ModuleList()
        for _ in range(depth):
            layer = nn.ModuleDict({
                'cross_attn_norm_q': nn.LayerNorm(dim),
                'cross_attn': CrossAttentionEfficient(dim, n_head, head_dim, dropout=dropout),
                'ffn': PreNorm(dim, FeedForward(dim, ff_dim, dropout=dropout)),
            })
            if use_self_attn:
                layer['self_attn'] = PreNorm(dim, Attention(dim, n_head, head_dim, dropout=dropout))
            self.layers.append(layer)
    
    def forward(self, wtokens, encoder_features_full, B, T):
        """
        Args:
            wtokens: (B*T, N, dim) - weight tokens for each frame
            encoder_features_full: (B, T*P, dim) - encoder output (NOT expanded)
            B: batch size
            T: number of frames
        
        Returns:
            (B*T, N, dim) - transformed weight tokens
        """
        N = wtokens.shape[1]
        
        # Add frame position to wtokens: (B*T, N, dim) -> (B, T, N, dim)
        x = wtokens.view(B, T, N, self.dim)
        x = x + self.frame_pos_embed  # (B, T, N, dim)
        x = x.view(B * T, N, self.dim)  # Back to (B*T, N, dim)
        
        # Normalize encoder features once (shared across all layers)
        encoder_normed = self.encoder_norm(encoder_features_full)  # (B, T*P, dim)
        
        for layer in self.layers:
            # Cross-attention (memory-efficient)
            q_normed = layer['cross_attn_norm_q'](x).view(B, T, N, self.dim)
            x = x + layer['cross_attn'](q_normed, encoder_normed, B, T, N)
            
            # Self-attention (optional)
            if self.use_self_attn:
                x = x + layer['self_attn'](x)
            
            # Feedforward
            x = x + layer['ffn'](x)
        
        return x


class CrossAttentionVideoLevel(nn.Module):
    """Standard cross-attention: N queries attend to T*P key-values.

    Used by the 3D Gaussian decoder to predict video-level Gaussians. Queries
    are not frame-specific — they represent the shared set of 3D Gaussians.
    """

    def __init__(self, dim, n_head, head_dim, dropout=0.):
        super().__init__()
        self.n_head = n_head
        self.head_dim = head_dim
        inner_dim = n_head * head_dim

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.dropout = dropout
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, query, key_value):
        """
        Args:
            query:     (B, N, dim)
            key_value: (B, S, dim)  where S = T*P
        Returns:
            (B, N, dim)
        """
        q = einops.rearrange(self.to_q(query), 'b n (h d) -> b h n d', h=self.n_head)
        k = einops.rearrange(self.to_k(key_value), 'b s (h d) -> b h s d', h=self.n_head)
        v = einops.rearrange(self.to_v(key_value), 'b s (h d) -> b h s d', h=self.n_head)

        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = einops.rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class CrossAttentionDecoderVideoLevel(nn.Module):
    """
    Cross-attention decoder that produces video-level (not per-frame) outputs.

    Designed for the 3D Gaussian approach: N shared query tokens attend to ALL
    encoder features (B, T*P, dim) and produce (B, N, dim) output — one set
    of tokens for the entire video.
    """

    def __init__(self, dim, depth, n_head, head_dim, ff_dim, dropout=0.,
                 use_self_attn=True):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.use_self_attn = use_self_attn

        self.encoder_norm = nn.LayerNorm(dim)

        self.layers = nn.ModuleList()
        for _ in range(depth):
            layer = nn.ModuleDict({
                'cross_attn_norm_q': nn.LayerNorm(dim),
                'cross_attn': CrossAttentionVideoLevel(dim, n_head, head_dim, dropout=dropout),
                'ffn': PreNorm(dim, FeedForward(dim, ff_dim, dropout=dropout)),
            })
            if use_self_attn:
                layer['self_attn'] = PreNorm(dim, Attention(dim, n_head, head_dim, dropout=dropout))
            self.layers.append(layer)

    def forward(self, wtokens, encoder_features):
        """
        Args:
            wtokens:          (B, N, dim)
            encoder_features: (B, T*P, dim)
        Returns:
            (B, N, dim)
        """
        x = wtokens
        enc = self.encoder_norm(encoder_features)

        for layer in self.layers:
            q_normed = layer['cross_attn_norm_q'](x)
            x = x + layer['cross_attn'](q_normed, enc)

            if self.use_self_attn:
                x = x + layer['self_attn'](x)

            x = x + layer['ffn'](x)

        return x


class CrossAttentionRoPEEfficient(nn.Module):
    """
    Memory-efficient cross-attention with 3D RoPE (2D spatial + 1D temporal).
    
    Position encoding:
    - Queries (wtokens): 1D temporal RoPE (which frame they're predicting)
    - Keys (patches): 2D spatial RoPE (h, w position) + 1D temporal RoPE (frame index)
    
    This allows the model to understand BOTH:
    - Which spatial location a patch represents (top-left vs bottom-right)
    - Which frame a patch comes from (temporal position)
    
    Memory optimization: Encoder features (B, T*P, dim) are NOT expanded.
    """
    
    def __init__(self, dim, n_head, head_dim, num_frames, patches_per_frame, 
                 grid_size=None, dropout=0.):
        super().__init__()
        self.n_head = n_head
        self.head_dim = head_dim
        self.num_frames = num_frames
        self.patches_per_frame = patches_per_frame
        inner_dim = n_head * head_dim
        
        # Infer grid size from patches_per_frame if not provided
        if grid_size is None:
            grid_h = grid_w = int(patches_per_frame ** 0.5)
            assert grid_h * grid_w == patches_per_frame, \
                f"patches_per_frame {patches_per_frame} must be a perfect square if grid_size not provided"
        else:
            grid_h, grid_w = grid_size
        self.grid_h = grid_h
        self.grid_w = grid_w
        
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.dropout = dropout
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )
        
        # Precompute 1D temporal RoPE frequencies for queries
        cos_t, sin_t = compute_rope_freqs_1d(head_dim, num_frames)
        self.register_buffer('temporal_cos', cos_t)  # (T, head_dim)
        self.register_buffer('temporal_sin', sin_t)  # (T, head_dim)
        
        # Precompute 3D spatio-temporal RoPE for keys
        # Split head_dim: first 2/3 for spatial (2D), last 1/3 for temporal (1D)
        # Actually, let's use a cleaner split: half spatial, half temporal
        self.spatial_dim = head_dim // 2
        self.temporal_dim = head_dim - self.spatial_dim
        
        # 2D spatial RoPE for (h, w)
        cos_s, sin_s = compute_rope_freqs_2d(self.spatial_dim, grid_h, grid_w)
        self.register_buffer('spatial_cos', cos_s)  # (P, spatial_dim)
        self.register_buffer('spatial_sin', sin_s)  # (P, spatial_dim)
        
        # 1D temporal RoPE for keys (using temporal_dim)
        cos_kt, sin_kt = compute_rope_freqs_1d(self.temporal_dim, num_frames)
        self.register_buffer('key_temporal_cos', cos_kt)  # (T, temporal_dim)
        self.register_buffer('key_temporal_sin', sin_kt)  # (T, temporal_dim)
    
    def forward(self, query, key_value, B, T):
        """
        Args:
            query: (B*T, N, dim) - wtokens for each frame
            key_value: (B, T*P, dim) - encoder features (NOT expanded!)
            B: batch size
            T: number of frames
        
        Memory-efficient: K,V are (B, T*P, dim) shared across all T frames' queries.
        """
        N = query.shape[1]
        P = self.patches_per_frame
        
        # Reshape query: (B*T, N, dim) -> (B, T, N, dim)
        query = query.view(B, T, N, -1)
        
        # Project Q from queries, K/V from encoder (no expansion needed!)
        q = self.to_q(query)  # (B, T, N, inner_dim)
        k = self.to_k(key_value)  # (B, T*P, inner_dim)
        v = self.to_v(key_value)  # (B, T*P, inner_dim)
        
        # Reshape to heads
        q = einops.rearrange(q, 'b t n (h d) -> b h t n d', h=self.n_head)  # (B, h, T, N, d)
        k = einops.rearrange(k, 'b tp (h d) -> b h tp d', h=self.n_head)  # (B, h, T*P, d)
        v = einops.rearrange(v, 'b tp (h d) -> b h tp d', h=self.n_head)  # (B, h, T*P, d)
        
        # ===== Apply temporal RoPE to queries (full head_dim) =====
        for t in range(T):
            cos_t = self.temporal_cos[t].view(1, 1, 1, self.head_dim)
            sin_t = self.temporal_sin[t].view(1, 1, 1, self.head_dim)
            q[:, :, t] = apply_rope_qk(q[:, :, t], cos_t, sin_t)
        
        # ===== Apply 3D RoPE to keys (spatial + temporal) =====
        # Reshape keys: (B, h, T*P, d) -> (B, h, T, P, d)
        k = k.view(B, self.n_head, T, P, self.head_dim)
        
        # Split head_dim for spatial and temporal
        k_spatial = k[..., :self.spatial_dim]  # (B, h, T, P, spatial_dim)
        k_temporal = k[..., self.spatial_dim:]  # (B, h, T, P, temporal_dim)
        
        # Apply 2D spatial RoPE to k_spatial (same for all frames)
        # spatial_cos/sin: (P, spatial_dim)
        cos_s = self.spatial_cos.view(1, 1, 1, P, self.spatial_dim)
        sin_s = self.spatial_sin.view(1, 1, 1, P, self.spatial_dim)
        k_spatial = apply_rope_qk(k_spatial, cos_s, sin_s)
        
        # Apply 1D temporal RoPE to k_temporal
        for t in range(T):
            cos_t = self.key_temporal_cos[t].view(1, 1, 1, self.temporal_dim)
            sin_t = self.key_temporal_sin[t].view(1, 1, 1, self.temporal_dim)
            k_temporal[:, :, t] = apply_rope_qk(k_temporal[:, :, t], cos_t, sin_t)
        
        # Concatenate back
        k = torch.cat([k_spatial, k_temporal], dim=-1)  # (B, h, T, P, head_dim)
        k = k.view(B, self.n_head, T * P, self.head_dim)
        
        # Flatten queries: (B, h, T, N, d) -> (B, h, T*N, d)
        q = einops.rearrange(q, 'b h t n d -> b h (t n) d')
        
        # Attention: (B, h, T*N, d) @ (B, h, T*P, d) -> (B, h, T*N, d)
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
        )
        
        # Reshape back: (B, h, T*N, d) -> (B*T, N, inner_dim)
        out = einops.rearrange(out, 'b h (t n) d -> (b t) n (h d)', t=T, n=N)
        return self.to_out(out)


def apply_rope_qk(x, cos, sin):
    """Apply RoPE to query/key tensor using interleaved format.
    
    Args:
        x: (..., head_dim) tensor
        cos: (..., head_dim) cos frequencies (interleaved)
        sin: (..., head_dim) sin frequencies (interleaved)
    
    Returns:
        Rotated tensor with same shape
    """
    # RoPE with interleaved format: [x0, x1, x2, x3, ...] -> rotate pairs
    x_even = x[..., 0::2]  # x0, x2, x4, ...
    x_odd = x[..., 1::2]   # x1, x3, x5, ...
    cos_even = cos[..., 0::2]
    sin_even = sin[..., 0::2]
    
    # Rotate: (x_even, x_odd) -> (x_even*cos - x_odd*sin, x_even*sin + x_odd*cos)
    x_rotated_even = x_even * cos_even - x_odd * sin_even
    x_rotated_odd = x_even * sin_even + x_odd * cos_even
    
    # Interleave back
    x_rotated = torch.stack([x_rotated_even, x_rotated_odd], dim=-1)
    return x_rotated.flatten(-2)


@register('cross_attention_decoder_temporal_rope')
class CrossAttentionDecoderTemporalRoPE(nn.Module):
    """
    Cross-Attention Decoder with 3D RoPE (2D spatial + 1D temporal).
    
    Uses Rotary Position Embeddings to encode:
    - Queries (wtokens): 1D temporal RoPE (which frame they're predicting)
    - Keys (patches): 2D spatial RoPE (h, w) + 1D temporal RoPE (frame index)
    
    This allows the model to understand BOTH spatial and temporal relationships
    without requiring learned position embeddings from the tokenizer.
    
    Memory optimization: Encoder features (B, T*P, dim) are NOT expanded.
    
    Args:
        dim: model dimension
        depth: number of decoder layers
        n_head: number of attention heads
        head_dim: dimension per head
        ff_dim: feedforward hidden dimension
        num_frames: number of frames T
        patches_per_frame: number of patches per frame P
        grid_size: (H, W) tuple for spatial grid (optional, inferred from patches_per_frame)
        dropout: dropout rate
        use_self_attn: if False, uses Perceiver-style cross-attn → FFN only (default True)
    """
    
    def __init__(self, dim, depth, n_head, head_dim, ff_dim, num_frames, 
                 patches_per_frame, grid_size=None, dropout=0., use_self_attn=True):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.num_frames = num_frames
        self.n_head = n_head
        self.head_dim = head_dim
        self.patches_per_frame = patches_per_frame
        self.grid_size = grid_size
        self.use_self_attn = use_self_attn
        
        # Separate norm for encoder features (applied once, shared across layers)
        self.encoder_norm = nn.LayerNorm(dim)
        
        self.layers = nn.ModuleList()
        for _ in range(depth):
            layer = nn.ModuleDict({
                'cross_attn_norm_q': nn.LayerNorm(dim),
                'cross_attn': CrossAttentionRoPEEfficient(
                    dim, n_head, head_dim, num_frames, patches_per_frame, 
                    grid_size=grid_size, dropout=dropout
                ),
                'ffn': PreNorm(dim, FeedForward(dim, ff_dim, dropout=dropout)),
            })
            if use_self_attn:
                layer['self_attn'] = PreNorm(dim, Attention(dim, n_head, head_dim, dropout=dropout))
            self.layers.append(layer)
    
    def forward(self, wtokens, encoder_features_full, B, T):
        """
        Args:
            wtokens: (B*T, N, dim) - weight tokens for each frame
            encoder_features_full: (B, T*P, dim) - encoder output (NOT expanded)
            B: batch size
            T: number of frames
        
        Returns:
            (B*T, N, dim) - transformed weight tokens
        """
        x = wtokens
        
        # Normalize encoder features once (shared across all layers and frames)
        encoder_normed = self.encoder_norm(encoder_features_full)  # (B, T*P, dim)
        
        for layer in self.layers:
            # Cross-attention with RoPE (memory-efficient - no expansion)
            q_normed = layer['cross_attn_norm_q'](x)
            x = x + layer['cross_attn'](q_normed, encoder_normed, B, T)
            
            # Self-attention (optional)
            if self.use_self_attn:
                x = x + layer['self_attn'](x)
            
            # Feedforward
            x = x + layer['ffn'](x)
        
        return x
