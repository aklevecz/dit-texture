"""
DiT with Windowed Attention (Swin-like) for Infinite Texture Scaling

Replaces Global Attention with Local Windowed Attention.
This makes the model translationally invariant and allows for O(N) memory scaling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math


def window_partition(x, window_size):
    """
    Args:
        x: (B, H, W, C)
        window_size (int): window size
    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    """
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image
    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    """Apply rotary position embeddings to query and key tensors."""
    # q, k: (B, num_heads, N, head_dim)
    # cos, sin: (N, head_dim)
    
    # Reshape cos/sin for broadcasting
    # We need to match the shape of q and k
    # q is (B*num_windows, num_heads, window_size*window_size, head_dim)
    
    cos = cos.unsqueeze(0).unsqueeze(0) # (1, 1, N, D)
    sin = sin.unsqueeze(0).unsqueeze(0)
    
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding for 2D Windows
    """
    def __init__(self, dim, window_size=8, base=10000):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.base = base
        
        # Precompute for the fixed window size
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        
        # Compute fixed cos/sin for the window
        self._compute_cos_sin(window_size)

    def _compute_cos_sin(self, window_size):
        dim_per_axis = self.dim // 4
        
        pos = torch.arange(window_size).float()
        
        freqs_h = torch.outer(pos, self.inv_freq[:dim_per_axis])
        freqs_w = torch.outer(pos, self.inv_freq[:dim_per_axis])
        
        freqs_h_2d = freqs_h.unsqueeze(1).expand(window_size, window_size, dim_per_axis)
        freqs_w_2d = freqs_w.unsqueeze(0).expand(window_size, window_size, dim_per_axis)
        
        freqs = torch.cat([freqs_h_2d, freqs_w_2d], dim=-1)
        freqs = freqs.reshape(-1, dim_per_axis * 2)
        
        cos = freqs.cos()
        sin = freqs.sin()
        
        cos = torch.cat([cos, cos], dim=-1)
        sin = torch.cat([sin, sin], dim=-1)
        
        self.register_buffer("cos_cached", cos)
        self.register_buffer("sin_cached", sin)

    def forward(self):
        return self.cos_cached, self.sin_cached


class WindowAttention(nn.Module):
    """Windowed Multi-head attention with RoPE"""
    def __init__(self, dim, num_heads=8, window_size=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.window_size = window_size

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        
        # RoPE is now local to the window
        self.rope = RotaryEmbedding(self.head_dim, window_size=window_size)

    def forward(self, x):
        # x: (B*num_windows, window_size*window_size, C)
        B_, N, C = x.shape
        
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Apply RoPE (local)
        rope_cos, rope_sin = self.rope()
        q, k = apply_rotary_pos_emb(q, k, rope_cos, rope_sin)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        return x


class DiTBlock(nn.Module):
    """DiT block with Windowed Attention and Shifted Windows"""
    def __init__(self, hidden_size, num_heads, window_size=8, shift_size=0, mlp_ratio=4.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.window_size = window_size
        self.shift_size = shift_size
        
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = WindowAttention(hidden_size, num_heads=num_heads, window_size=window_size)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, hidden_size)
        )

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        # x: (B, H, W, C) - Note: Input is now spatial!
        B, H, W, C = x.shape
        
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c).chunk(6, dim=1)
            
        # Reshape modulation for spatial broadcasting
        # (B, 6*C) -> (B, 1, 1, 6*C)
        
        shortcut = x
        x = self.norm1(x)
        x = x * (1 + scale_msa.view(B, 1, 1, C)) + shift_msa.view(B, 1, 1, C)
        
        # Cyclic Shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        # Partition Windows
        x_windows = window_partition(shifted_x, self.window_size) # (B*nW, ws, ws, C)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C) # (B*nW, ws*ws, C)

        # W-MSA / SW-MSA
        attn_windows = self.attn(x_windows) # (B*nW, ws*ws, C)

        # Merge Windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W) # (B, H, W, C)

        # Reverse Cyclic Shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        # Residual
        x = shortcut + gate_msa.view(B, 1, 1, C) * x

        # MLP
        shortcut = x
        x = self.norm2(x)
        x = x * (1 + scale_mlp.view(B, 1, 1, C)) + shift_mlp.view(B, 1, 1, C)
        x = self.mlp(x)
        x = shortcut + gate_mlp.view(B, 1, 1, C) * x

        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        # We predict pixels directly from the spatial feature map
        # If patch_size > 1, we need to upsample or use pixel shuffle
        # Here we assume we are working in patch space, so we project to patch_size*patch_size*C
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        # x: (B, H, W, C)
        B, H, W, C = x.shape
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = self.norm_final(x) * (1 + scale.view(B, 1, 1, C)) + shift.view(B, 1, 1, C)
        x = self.linear(x)
        return x


class DiT_Texture_RoPE(nn.Module):
    """
    DiT with Windowed Attention (Translation Invariant)
    """
    def __init__(
        self,
        img_size=256, # Training size
        patch_size=4, # Smaller patch size for better detail
        in_channels=3,
        hidden_size=384,
        depth=8,
        num_heads=6,
        mlp_ratio=4.0,
        num_classes=47,
        window_size=8 # Window size in patches (e.g. 8x4 = 32 pixels)
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.num_heads = num_heads
        self.window_size = window_size

        # Patch embedding
        self.x_embedder = nn.Conv2d(in_channels, hidden_size, kernel_size=patch_size, stride=patch_size)

        # Timestep embedding
        self.t_embedder = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size)
        )

        # Class embedding
        self.y_embedder = nn.Embedding(num_classes, hidden_size)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            DiTBlock(
                hidden_size, 
                num_heads, 
                window_size=window_size, 
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio
            )
            for i in range(depth)
        ])

        # Final layer
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)

        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        w = self.x_embedder.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.bias, 0)

        nn.init.normal_(self.t_embedder[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder[2].weight, std=0.02)

        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[1].bias, 0)

    def unpatchify(self, x):
        """
        x: (B, H, W, patch_size*patch_size*C)
        """
        c = self.out_channels
        p = self.patch_size
        B, H, W, _ = x.shape
        
        x = x.reshape(shape=(B, H, W, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(B, c, H * p, W * p))
        return imgs

    def forward(self, x, t, y):
        """
        x: (N, C, H, W)
        """
        # Patch embedding
        x = self.x_embedder(x)  # (N, hidden_size, H/p, W/p)
        
        # We keep it as a spatial grid (B, C, H, W) -> (B, H, W, C)
        x = x.permute(0, 2, 3, 1) # (N, H/p, W/p, hidden_size)
        
        # Timestep embedding
        t_emb = self.t_embedder(self.timestep_embedding(t, x.shape[-1]))
        
        # Class embedding
        y_emb = self.y_embedder(y)
        
        # Combine conditioning
        c = t_emb + y_emb
        
        # Transformer blocks (Windowed)
        for block in self.blocks:
            x = block(x, c)
            
        # Final layer
        x = self.final_layer(x, c)
        x = self.unpatchify(x)
        
        return x

    @staticmethod
    def timestep_embedding(timesteps, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=timesteps.device)
        args = timesteps[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding


class GaussianDiffusion:
    """Gaussian diffusion process"""
    def __init__(self, timesteps=1000, beta_schedule='cosine'):
        self.timesteps = timesteps

        if beta_schedule == 'linear':
            betas = torch.linspace(0.0001, 0.02, timesteps)
        elif beta_schedule == 'cosine':
            betas = self.cosine_beta_schedule(timesteps)
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")

        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)

        # Precompute values for q_sample (forward diffusion)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    @staticmethod
    def cosine_beta_schedule(timesteps, s=0.008):
        """Cosine schedule as proposed in Improved DDPM"""
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)

    def q_sample(self, x_start, t, noise=None):
        """
        Forward diffusion process: add noise to x_start at timestep t

        Args:
            x_start: Clean image tensor (B, C, H, W)
            t: Timestep tensor (B,)
            noise: Optional noise tensor (B, C, H, W). If None, random noise is used.

        Returns:
            Noisy image at timestep t
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
