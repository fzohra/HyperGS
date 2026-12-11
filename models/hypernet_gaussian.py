import torch
import torch.nn as nn
import torch.nn.functional as F
import einops

import models
from models import register


# ---------------------------------------------------------------------------
# Attention-free decoders for the architecture-ablation experiments
# ---------------------------------------------------------------------------

class _GlobalContextInjection(nn.Module):
    """Pool patch tokens to a single global vector and add it to wtokens.

    Shape contract: wtokens (B*T, n_wtokens, dim), frame_tokens (B*T, P, dim).
    """

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, wtokens, frame_tokens):
        ctx = frame_tokens.mean(dim=1, keepdim=True)        # (B*T, 1, dim)
        return wtokens + self.proj(self.norm(ctx))


class IdentityDecoder(nn.Module):
    """`decoder_depth == 0` baseline: just inject mean-pooled context.

    Equivalent to "what if the decoder is replaced by a single global
    feature add?" -- the absolute lower bound for per-frame conditioning
    (no per-token learned interaction at all).
    """

    def __init__(self, dim):
        super().__init__()
        self.context = _GlobalContextInjection(dim)

    def forward(self, wtokens, frame_tokens):
        return self.context(wtokens, frame_tokens)


class LinearDecoder(nn.Module):
    """Per-token Linear decoder: each layer is PreNorm + Linear(dim, dim) + residual.

    Strictest "attention-removed, FFN-removed" ablation: it lets the wtokens
    transform individually but cannot mix information across tokens or
    expand to a larger hidden width.
    """

    def __init__(self, dim, depth):
        super().__init__()
        from models.transformer import PreNorm
        self.context = _GlobalContextInjection(dim)
        self.layers = nn.ModuleList([
            PreNorm(dim, nn.Linear(dim, dim)) for _ in range(depth)
        ])

    def forward(self, wtokens, frame_tokens):
        x = self.context(wtokens, frame_tokens)
        for layer in self.layers:
            x = x + layer(x)
        return x


class MlpDecoder(nn.Module):
    """Per-token MLP decoder: each layer is PreNorm + FFN(dim->ff_dim->dim) + residual.

    Same as the self-attn decoder's FFN sub-block, with the attention sub-block
    removed. Answers "what does attention add when FFN width is held fixed?".
    """

    def __init__(self, dim, depth, ff_dim, dropout=0.):
        super().__init__()
        from models.transformer import PreNorm, FeedForward
        self.context = _GlobalContextInjection(dim)
        self.layers = nn.ModuleList([
            PreNorm(dim, FeedForward(dim, ff_dim, dropout=dropout))
            for _ in range(depth)
        ])

    def forward(self, wtokens, frame_tokens):
        x = self.context(wtokens, frame_tokens)
        for layer in self.layers:
            x = x + layer(x)
        return x


@register('hypernet_gaussian_v3')
class Hypernet_gaussian_v3(nn.Module):
    """
    Hypernet Gaussian v3 with configurable encoder-decoder architecture.
    
    Key differences from v2:
    - Encoder (optional) performs full spatio-temporal attention across ALL frames
    - Decoder (required) processes per-frame representations with wtokens
    - Supports multiple encoder types: standard, 3D RoPE, or factorized spatio-temporal
    - Uses tokenizer's native spatio-temporal position embeddings
    
    Architecture:
    - Tokenizer: Processes full video (B, C, T, H, W) -> (B, T*P, dim) with
                 built-in spatio-temporal position embeddings
    
    - When encoder_depth=0 (no encoder):
        - Frames processed independently like v2
        - Reshape to (B*T, P, dim) -> Decoder with wtokens
    
    - When encoder_depth>0 (has encoder):
        - Encoder: (B, T*P, dim) spatio-temporal attention (NO wtokens)
        - Reshape to (B*T, P, dim) -> Decoder with wtokens
    
    - Decoder always required: processes wtokens per-frame
    
    Encoder types:
    - 'standard': Standard transformer, no RoPE (uses tokenizer's pos_embed)
    - 'rope_3d': Full 3D RoPE attention O((T*H*W)²) - memory intensive!
    - 'factorized_st': Factorized spatial+temporal attention with RoPE - memory efficient!
    - 'spatial_only': Spatial attention only, no temporal (ablation)
    
    Decoder types:
    - 'self_attn': Self-attention on [frame_tokens, wtokens] per-frame (default)
    - 'cross_attn': Cross-attention where wtokens query ALL encoder features across frames
    

    Args:
        tokenizer: tokenizer config - should have num_frm_input=T for temporal support
        gaussian_net: gaussian rendering network config
        num_token_layer: list specifying number of tokens per parameter
        transformer_encoder: base transformer config (used to extract dim, n_head, etc.)
        encoder_depth: number of encoder blocks for spatio-temporal attention (0 = no encoder)
        decoder_depth: number of decoder blocks for per-frame prediction (must be > 0)
        encoder_type: 'standard', 'rope_3d', 'factorized_st', or 'spatial_only'
        decoder_type: 'self_attn' (default) or 'cross_attn'
        decoder_self_attn: for cross_attn decoder, include self-attn among wtokens (default True)
        use_rope_decoder: whether to use RoPE for decoder (2D for self_attn, 3D for cross_attn)
        grid_size: (H, W) tuple for spatial grid (required if using RoPE)
        num_frames: number of frames (T) - must match tokenizer's num_frm_input
        gradient_checkpointing: save memory by recomputing activations (default False)
    """

    def __init__(self, tokenizer, gaussian_net, num_token_layer, transformer_encoder,
                 encoder_depth=3, decoder_depth=3,
                 encoder_type='standard', decoder_type='self_attn',
                 decoder_self_attn=True,
                 use_rope_decoder=False, 
                 grid_size=None, num_frames=8, gradient_checkpointing=False, rope_on_wtokens=False,
                 use_skip_connection=False, temporal_window_size=None,
                 gaussian_type='2d'):
        super().__init__()
        self.gaussian_type = gaussian_type

        # decoder_depth == 0 is allowed for the architecture-ablation
        # experiments (lower-bound "no per-token interaction" baseline). The 3d_slice and cross_attn paths
        # still require depth > 0 because their decoders need at least one
        # cross-attn block to reach the patch tokens.
        if decoder_depth < 0:
            raise ValueError(
                f"decoder_depth must be >= 0 (got {decoder_depth}). ")
        if decoder_depth == 0 and (gaussian_type == '3d_slice'
                                    or decoder_type == 'cross_attn'):
            raise ValueError(
                f"decoder_depth=0 is not supported with "
                f"gaussian_type={gaussian_type}, decoder_type={decoder_type}. "
                "Only the self-attn / mlp / linear decoder paths support "
                "the no-decoder fall-off ablation.")
        
        # Extract transformer hyperparameters from config
        dim = transformer_encoder['args']['dim']
        n_head = transformer_encoder['args']['n_head']
        head_dim = transformer_encoder['args']['head_dim']
        ff_dim = transformer_encoder['args']['ff_dim']
        dropout = transformer_encoder['args'].get('dropout', 0.)
        
        self.gradient_checkpointing = gradient_checkpointing
        self.use_skip_connection = use_skip_connection
        
        self.dim = dim
        self.encoder_depth = encoder_depth
        self.decoder_depth = decoder_depth
        self.encoder_type = encoder_type
        self.decoder_type = decoder_type
        self.use_rope_decoder = use_rope_decoder
        self.grid_size = grid_size
        self.num_frames = num_frames
        
        self.gaussian_net_cfg = gaussian_net
        # Tokenizer handles spatio-temporal position embeddings internally
        # Configure with num_frm_input=T and tubelet_size=1 for per-frame tokens
        self.tokenizer_model = models.make(tokenizer, args={'dim': dim})
        
        # Set up gaussian parameters
        self.set_up_gaussian_net(gaussian_net, num_token_layer)
        
        # Create weight tokens for gaussian prediction
        n_wtokens = 0
        self.wtoken_postfc = nn.ModuleDict()
        self.wtoken_rng = dict()
        
        for i, (name, shape) in enumerate(self.param_shapes.items()):
            g = min(num_token_layer[i], shape[0])
            self.wtoken_postfc[name] = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, shape[1]),
            )
            self.wtoken_rng[name] = (n_wtokens, n_wtokens + g)
            n_wtokens += g
        self.wtokens = nn.Parameter(torch.randn(n_wtokens, dim))
        self.n_wtokens = n_wtokens
        
        # Build encoder (spatio-temporal attention across all frames)
        # Encoder processes frame tokens only (no wtokens)
        if encoder_depth > 0:
            if encoder_type == 'rope_3d':
                if grid_size is None:
                    raise ValueError("grid_size is required when encoder_type='rope_3d'")
                # 3D grid: (T, H, W) - encoder processes all frames jointly
                encoder_grid_size_3d = (num_frames, grid_size[0], grid_size[1])
                self.encoder = self._build_transformer_3d(
                    dim, encoder_depth, n_head, head_dim, ff_dim, dropout,
                    grid_size_3d=encoder_grid_size_3d, n_wtokens=0,
                    gradient_checkpointing=gradient_checkpointing
                )
            elif encoder_type == 'factorized_st':
                if grid_size is None:
                    raise ValueError("grid_size is required when encoder_type='factorized_st'")
                # Factorized spatio-temporal: spatial attn + temporal attn per layer
                encoder_grid_size_3d = (num_frames, grid_size[0], grid_size[1])
                self.encoder = self._build_transformer_factorized_st(
                    dim, encoder_depth, n_head, head_dim, ff_dim, dropout,
                    grid_size_3d=encoder_grid_size_3d,
                    temporal_window_size=temporal_window_size
                )
            elif encoder_type == 'spatial_only':
                if grid_size is None:
                    raise ValueError("grid_size is required when encoder_type='spatial_only'")
                encoder_grid_size_3d = (num_frames, grid_size[0], grid_size[1])
                self.encoder = self._build_transformer_spatial_only(
                    dim, encoder_depth, n_head, head_dim, ff_dim, dropout,
                    grid_size_3d=encoder_grid_size_3d
                )
            else:  # 'standard'
                self.encoder = self._build_transformer(
                    dim, encoder_depth, n_head, head_dim, ff_dim, dropout
                )
        else:
            self.encoder = None
        
        # Build decoder
        # decoder_depth=0 short-circuits to IdentityDecoder regardless of
        # decoder_type (the "no decoder at all" baseline).
        if decoder_depth == 0:
            self.decoder = IdentityDecoder(dim)
        elif decoder_type == 'mlp':
            self.decoder = MlpDecoder(dim, decoder_depth, ff_dim, dropout)
        elif decoder_type == 'linear':
            self.decoder = LinearDecoder(dim, decoder_depth)
        elif gaussian_type == '3d_slice':
            self.decoder = self._build_cross_attention_decoder_video_level(
                dim, decoder_depth, n_head, head_dim, ff_dim, dropout,
                use_self_attn=decoder_self_attn
            )
        elif decoder_type == 'cross_attn':
            if grid_size is None:
                raise ValueError("grid_size is required for cross_attn decoder")
            patches_per_frame = grid_size[0] * grid_size[1]
            if use_rope_decoder:
                self.decoder = self._build_cross_attention_decoder_rope(
                    dim, decoder_depth, n_head, head_dim, ff_dim,
                    num_frames, patches_per_frame, grid_size, dropout,
                    use_self_attn=decoder_self_attn
                )
            else:
                self.decoder = self._build_cross_attention_decoder(
                    dim, decoder_depth, n_head, head_dim, ff_dim, num_frames, dropout,
                    use_self_attn=decoder_self_attn
                )
        else:  # 'self_attn' (default)
            if use_rope_decoder:
                if grid_size is None:
                    raise ValueError("grid_size is required when use_rope_decoder=True")
                self.decoder = self._build_transformer_2d(
                    dim, decoder_depth, n_head, head_dim, ff_dim, dropout,
                    grid_size=grid_size, n_wtokens=n_wtokens,
                    rope_on_wtokens=rope_on_wtokens,
                    gradient_checkpointing=gradient_checkpointing
                )
            else:
                self.decoder = self._build_transformer(
                    dim, decoder_depth, n_head, head_dim, ff_dim, dropout
                )
        
        self.gaussian_model = models.make(gaussian_net)
    
    def _build_transformer(self, dim, depth, n_head, head_dim, ff_dim, dropout):
        """Build a standard transformer encoder (no RoPE)."""
        from models.transformer import TransformerEncoder
        return TransformerEncoder(
            dim=dim, depth=depth, n_head=n_head,
            head_dim=head_dim, ff_dim=ff_dim, dropout=dropout
        )
    
    def _build_transformer_2d(self, dim, depth, n_head, head_dim, ff_dim, dropout,
                              grid_size, n_wtokens, rope_on_wtokens=False, gradient_checkpointing=False):
        """Build a transformer encoder with 2D RoPE for spatial sequences."""
        from models.transformer import TransformerEncoderRoPE
        return TransformerEncoderRoPE(
            dim=dim, depth=depth, n_head=n_head,
            head_dim=head_dim, ff_dim=ff_dim, 
            grid_size=grid_size, n_wtokens=n_wtokens,
            rope_on_wtokens=rope_on_wtokens,
            dropout=dropout, gradient_checkpointing=gradient_checkpointing
        )
    
    def _build_transformer_3d(self, dim, depth, n_head, head_dim, ff_dim, dropout,
                              grid_size_3d, n_wtokens, gradient_checkpointing=False):
        """Build a transformer encoder with 3D RoPE for spatio-temporal sequences."""
        from models.transformer import TransformerEncoderRoPE3D
        return TransformerEncoderRoPE3D(
            dim=dim, depth=depth, n_head=n_head,
            head_dim=head_dim, ff_dim=ff_dim, 
            grid_size=grid_size_3d, n_wtokens=n_wtokens,
            dropout=dropout, gradient_checkpointing=gradient_checkpointing
        )
    
    def _build_transformer_factorized_st(self, dim, depth, n_head, head_dim, ff_dim, dropout,
                                         grid_size_3d, temporal_window_size=None):
        """Build a factorized spatio-temporal transformer with RoPE.
        
        Memory efficient alternative to full 3D attention:
        - Spatial attention within each frame (2D RoPE)
        - Temporal attention across frames (1D RoPE), optionally windowed
        
        Args:
            temporal_window_size: if set, temporal attention is restricted to
                non-overlapping windows of this many frames (must divide T evenly).
                None means full temporal attention across all frames.
        """
        from models.transformer import TransformerEncoderFactorizedST
        return TransformerEncoderFactorizedST(
            dim=dim, depth=depth, n_head=n_head,
            head_dim=head_dim, ff_dim=ff_dim,
            grid_size=grid_size_3d, dropout=dropout,
            temporal_window_size=temporal_window_size
        )
    
    def _build_transformer_spatial_only(self, dim, depth, n_head, head_dim, ff_dim, dropout,
                                        grid_size_3d):
        """Build a spatial-only transformer (ablation: no temporal attention)."""
        from models.transformer import TransformerEncoderSpatialOnly
        return TransformerEncoderSpatialOnly(
            dim=dim, depth=depth, n_head=n_head,
            head_dim=head_dim, ff_dim=ff_dim,
            grid_size=grid_size_3d, dropout=dropout
        )
    
    def _build_cross_attention_decoder(self, dim, depth, n_head, head_dim, ff_dim,
                                       num_frames, dropout, use_self_attn=True):
        """Build a cross-attention decoder where wtokens query encoder features."""
        from models.transformer import CrossAttentionDecoderTemporal
        return CrossAttentionDecoderTemporal(
            dim=dim, depth=depth, n_head=n_head,
            head_dim=head_dim, ff_dim=ff_dim,
            num_frames=num_frames, dropout=dropout,
            use_self_attn=use_self_attn
        )
    
    def _build_cross_attention_decoder_rope(self, dim, depth, n_head, head_dim, ff_dim,
                                            num_frames, patches_per_frame, grid_size, dropout,
                                            use_self_attn=True):
        """Build a cross-attention decoder with 3D RoPE (spatial + temporal)."""
        from models.transformer import CrossAttentionDecoderTemporalRoPE
        return CrossAttentionDecoderTemporalRoPE(
            dim=dim, depth=depth, n_head=n_head,
            head_dim=head_dim, ff_dim=ff_dim,
            num_frames=num_frames, patches_per_frame=patches_per_frame,
            grid_size=grid_size, dropout=dropout,
            use_self_attn=use_self_attn
        )

    def _build_cross_attention_decoder_video_level(self, dim, depth, n_head, head_dim,
                                                   ff_dim, dropout, use_self_attn=True):
        """Build a video-level cross-attention decoder for 3D Gaussian prediction."""
        from models.transformer import CrossAttentionDecoderVideoLevel
        return CrossAttentionDecoderVideoLevel(
            dim=dim, depth=depth, n_head=n_head,
            head_dim=head_dim, ff_dim=ff_dim,
            dropout=dropout, use_self_attn=use_self_attn
        )

    def set_up_gaussian_net(self, gaussian_net, num_token_layer):
        num_points = gaussian_net['args']['num_points']
        tok_num_layers = len(num_token_layer)
        gaussian_name = gaussian_net.get('name', '')
        if tok_num_layers == 1:
            if gaussian_name == 'gaussian_video_3d_slice':
                n_params = 12
                if gaussian_net['args'].get('use_base_opacity', False):
                    n_params += 1
                if gaussian_net['args'].get('use_color_drift', False):
                    n_params += 3
            else:
                n_params = 8
            self.param_shapes = {
                'all_gaussian_params': (num_points, n_params),
            }
        
    def forward(self, data):
        x = data['inp']
        B, C, T, H, W = x.shape
        
        # ========== TOKENIZE VIDEO ==========
        dtokens = self.tokenizer_model(data)  # (B, T*P, dim)
        
        total_tokens = dtokens.shape[1]
        P = total_tokens // T
        
        # Compute actual patch grid for dynamic-resolution encoders
        tok = self.tokenizer_model
        actual_h = H // tok.patch_size[0]
        actual_w = W // tok.patch_size[1]
        actual_t = T // tok.tubelet_size
        grid_override = None
        if (self.encoder_type in ('factorized_st', 'spatial_only')
                and (actual_h != self.grid_size[0] or actual_w != self.grid_size[1]
                     or actual_t != self.num_frames)):
            grid_override = (actual_t, actual_h, actual_w)
        
        # ========== INPAINTING MASK ==========
        # mask_mode controls how the patch_mask is applied:
        #   'drop'       – (default) encoder runs normally; decoder drops masked
        #                  frame tokens from the sequence (MAE-style).
        #   'enc+drop'   – encoder attention is masked (visible keys only)
        #                  AND decoder drops masked tokens.
        #   'attn'       – encoder + decoder both use attention masks
        #                  (original approach, kept for ablation).
        #   'none'       – mask is ignored; standard reconstruction.
        patch_mask = data.get('patch_mask', None)  # (H_p, W_p) bool, True=visible
        mask_mode = data.get('mask_mode', 'drop')
        
        # ========== ENCODE (optional) ==========
        if self.encoder is not None:
            enc_kwargs = {}
            if grid_override is not None:
                enc_kwargs['grid_override'] = grid_override
            if patch_mask is not None and mask_mode in ('enc+drop', 'attn'):
                flat_vis = patch_mask.flatten().bool().to(dtokens.device)
                key_mask = flat_vis[None, None, None, :]
                if self.encoder_type in ('factorized_st', 'spatial_only'):
                    enc_kwargs['spatial_attn_mask'] = key_mask
                else:
                    full_mask = flat_vis.unsqueeze(0).expand(T, -1).reshape(-1)
                    enc_kwargs['attn_mask'] = full_mask[None, None, None, :]
            encoder_out = self.encoder(dtokens, **enc_kwargs)
            if self.use_skip_connection:
                encoder_out = encoder_out + dtokens
            features = encoder_out
        else:
            features = dtokens
        
        # ========== DECODE ==========
        if self.gaussian_type == '3d_slice':
            wtokens = einops.repeat(self.wtokens, 'n d -> b n d', b=B)
            trans_out = self.decoder(wtokens, features)  # (B, N, dim)
        elif self.decoder_type == 'cross_attn':
            wtokens = einops.repeat(self.wtokens, 'n d -> b n d', b=B*T)
            trans_out = self.decoder(wtokens, features, B, T)  # (B*T, N, dim)
        elif (self.decoder_depth == 0
              or self.decoder_type in ('mlp', 'linear')):
            # Architecture-ablation decoders: take (wtokens, frame_tokens)
            # explicitly and inject mean-pooled context. No cross-token
            # interaction beyond the global pool.
            frame_tokens = features.view(B, T, P, self.dim).reshape(B * T, P, self.dim)
            wtokens = einops.repeat(self.wtokens, 'n d -> b n d', b=B*T)
            if patch_mask is not None and mask_mode in ('drop', 'enc+drop'):
                flat_vis = patch_mask.flatten().bool().to(frame_tokens.device)
                frame_tokens = frame_tokens[:, flat_vis, :]
            trans_out = self.decoder(wtokens, frame_tokens)
        else:
            frame_tokens = features.view(B, T, P, self.dim).reshape(B * T, P, self.dim)
            wtokens = einops.repeat(self.wtokens, 'n d -> b n d', b=B*T)

            if patch_mask is not None and mask_mode in ('drop', 'enc+drop'):
                flat_vis = patch_mask.flatten().bool().to(frame_tokens.device)
                frame_tokens = frame_tokens[:, flat_vis, :]
                decoder_seq = torch.cat([frame_tokens, wtokens], dim=1)
                decoder_out = self.decoder(decoder_seq)
            elif patch_mask is not None and mask_mode == 'attn':
                flat_vis = patch_mask.flatten().bool().to(frame_tokens.device)
                wtoken_vis = torch.ones(self.n_wtokens, dtype=torch.bool,
                                        device=frame_tokens.device)
                key_mask = torch.cat([flat_vis, wtoken_vis])
                dec_attn_mask = key_mask[None, None, None, :]
                decoder_seq = torch.cat([frame_tokens, wtokens], dim=1)
                decoder_out = self.decoder(decoder_seq, attn_mask=dec_attn_mask)
            else:
                decoder_seq = torch.cat([frame_tokens, wtokens], dim=1)
                decoder_out = self.decoder(decoder_seq)

            trans_out = decoder_out[:, -self.n_wtokens:, :]
        
        # ========== PROJECT TO GAUSSIAN PARAMETERS ==========
        params = dict()
        for name in self.param_shapes.keys():
            l, r = self.wtoken_rng[name]
            x = self.wtoken_postfc[name](trans_out[:, l:r, :])

        if self.gaussian_type == '3d_slice':
            params['all_gaussian_params'] = x  # (B, num_points, 12)
        else:
            params['xyz'] = x[:, :, :2]
            params['features_dc'] = x[:, :, 2:5]
            params['scaling'] = x[:, :, 5:7]
            params['rotation'] = x[:, :, 7:8]

        if data.get('return_latents', False):
            return trans_out

        return self.gaussian_model, params

