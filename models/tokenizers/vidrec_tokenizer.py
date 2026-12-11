import torch
import torch.nn as nn
import torch.nn.functional as F

from models import register


@register('vidrec_tokenizer')
class VidrecTokenizer(nn.Module):

    def __init__(self, input_size, patch_size, tubelet_size, dim, num_frm_input, padding=0, img_channels=3, apply_pos_embed=True):
        super().__init__()
        # if isinstance(input_size, int):
        #     input_size = (input_size, input_size)
        # if isinstance(patch_size, int):
        #     patch_size = (patch_size, patch_size)
        # if isinstance(padding, int):
        #     padding = (padding, padding)
        # self.patch_size = patch_size
        # self.padding = padding
        # self.prefc = nn.Linear(patch_size[0] * patch_size[1] * img_channels, dim)
        # n_patches = ((input_size[0] + padding[0] * 2) // patch_size[0]) * ((input_size[1] + padding[1] * 2)  // patch_size[1])
        # self.posemb = nn.Parameter(torch.randn(n_patches, dim))

        if isinstance(input_size, int):
            input_size = (input_size, input_size)
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        self.tubelet_size = int(tubelet_size)
        if isinstance(padding, int):
            padding = (padding, padding)

        self.grid_h = input_size[0] // patch_size[0]
        self.grid_w = input_size[1] // patch_size[1]
        self.num_t = num_frm_input // self.tubelet_size
        num_patches = self.grid_h * self.grid_w * self.num_t
        self.num_patches = num_patches
        self.patch_size = patch_size
        self.padding = padding
        self.dim = dim

        self.proj = nn.Conv3d(in_channels=img_channels, out_channels=dim, 
                            kernel_size = (self.tubelet_size,  patch_size[0], patch_size[1]), 
                            stride=(self.tubelet_size,  patch_size[0],  patch_size[1]))

        if apply_pos_embed:
            self.pos_embed = nn.Parameter(torch.randn(1, num_patches, dim))
        else:
            print("No positional embedding applied")
            self.pos_embed = None

    def _interpolate_pos_embed(self, new_t, new_h, new_w):
        """Bicubic-interpolate the spatial dims of pos_embed for a new grid size.

        pos_embed shape: (1, train_T * train_H * train_W, dim)
        Returns:          (1, new_t * new_h * new_w, dim)
        """
        pe = self.pos_embed  # (1, N, dim)
        train_h, train_w, train_t = self.grid_h, self.grid_w, self.num_t

        # Reshape to (1, T, H, W, dim)
        pe = pe.view(1, train_t, train_h, train_w, self.dim)

        # Interpolate spatial dims: (1, T, H, W, dim) -> treat as batch of T images
        pe = pe.reshape(train_t, train_h, train_w, self.dim)
        pe = pe.permute(0, 3, 1, 2)  # (T, dim, H, W)
        pe = F.interpolate(pe, size=(new_h, new_w), mode='bicubic', align_corners=False)
        pe = pe.permute(0, 2, 3, 1)  # (T, new_h, new_w, dim)

        # Interpolate temporal dim if needed
        if new_t != train_t:
            pe = pe.permute(1, 2, 3, 0)  # (new_h, new_w, dim, T)
            pe = pe.reshape(new_h * new_w * self.dim, 1, train_t)
            pe = F.interpolate(pe, size=new_t, mode='linear', align_corners=False)
            pe = pe.reshape(new_h, new_w, self.dim, new_t)
            pe = pe.permute(3, 0, 1, 2)  # (new_t, new_h, new_w, dim)

        return pe.reshape(1, new_t * new_h * new_w, self.dim)

    def forward(self, data):
        x = data['inp']
        B, C, T, H, W = x.shape

        # Project patches and flatten
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)  # (B, num_tokens, dim)

        if self.pos_embed is not None:
            actual_h = H // self.patch_size[0]
            actual_w = W // self.patch_size[1]
            actual_t = T // self.tubelet_size

            if actual_h == self.grid_h and actual_w == self.grid_w and actual_t == self.num_t:
                pe = self.pos_embed
            else:
                pe = self._interpolate_pos_embed(actual_t, actual_h, actual_w)

            pe_scale = data.get('pe_scale', 1.0)
            x = x + pe_scale * pe.expand(B, -1, -1).type_as(x).to(x.device)
        return x
