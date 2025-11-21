"""
DiT with Rotary Position Embeddings (RoPE) for Variable Resolution Support

RoPE naturally generalizes to different sequence lengths, enabling true
variable resolution inference without needing to interpolate positional embeddings.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    """Apply rotary position embeddings to query and key tensors."""
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding for 2D (image patches arranged in grid)

    This creates separate frequency embeddings for height and width dimensions,
    then combines them to create 2D rotary embeddings.
    """
    def __init__(self, dim, max_seq_len=4096, base=10000):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        # Create frequency basis
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

        # Cache for efficiency
        self._seq_len_cached = None
        self._cos_cached = None
        self._sin_cached = None

    def _compute_cos_sin(self, h, w, device):
        """Compute 2D rotary embeddings for a h x w grid"""
        # Each dimension gets half the embedding dims
        dim_per_axis = self.dim // 4  # Split among height and width, and cos/sin

        # Create position indices for height and width
        pos_h = torch.arange(h, device=device).float()
        pos_w = torch.arange(w, device=device).float()

        # Create frequency embeddings for each axis
        # Use first half of inv_freq for height, second half for width
        freqs_h = torch.outer(pos_h, self.inv_freq[:dim_per_axis])
        freqs_w = torch.outer(pos_w, self.inv_freq[:dim_per_axis])

        # Create 2D grid of frequencies
        # Shape: (h, w, dim_per_axis)
        freqs_h_2d = freqs_h.unsqueeze(1).expand(h, w, dim_per_axis)
        freqs_w_2d = freqs_w.unsqueeze(0).expand(h, w, dim_per_axis)

        # Concatenate height and width frequencies
        # Shape: (h, w, dim_per_axis * 2)
        freqs = torch.cat([freqs_h_2d, freqs_w_2d], dim=-1)

        # Flatten spatial dimensions: (h*w, dim_per_axis * 2)
        freqs = freqs.reshape(-1, dim_per_axis * 2)

        # Compute cos and sin, then duplicate to match full embedding dimension
        # We need to expand from dim/2 to dim by repeating
        cos = freqs.cos()
        sin = freqs.sin()

        # Expand to full dimension by repeating
        cos = torch.cat([cos, cos], dim=-1)  # (h*w, dim)
        sin = torch.cat([sin, sin], dim=-1)  # (h*w, dim)

        return cos, sin

    def forward(self, seq_len):
        """
        Args:
            seq_len: Number of patches (h * w)

        Returns:
            cos, sin: Rotary embeddings of shape (seq_len, dim)
        """
        # Infer h and w from seq_len (assume square grid)
        h = w = int(math.sqrt(seq_len))
        assert h * w == seq_len, f"seq_len {seq_len} must be a perfect square for 2D RoPE"

        # Check cache
        if self._seq_len_cached == seq_len and self._cos_cached is not None:
            return self._cos_cached, self._sin_cached

        # Compute new embeddings
        cos, sin = self._compute_cos_sin(h, w, self.inv_freq.device)

        # Cache
        self._seq_len_cached = seq_len
        self._cos_cached = cos
        self._sin_cached = sin

        return cos, sin


class Attention(nn.Module):
    """Multi-head attention with RoPE support"""
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, rope_cos, rope_sin):
        B, N, C = x.shape

        # Compute Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, num_heads, N, head_dim)

        # Apply RoPE to Q and K
        # rope_cos, rope_sin: (N, head_dim)
        rope_cos = rope_cos[:, :self.head_dim].unsqueeze(0).unsqueeze(0)  # (1, 1, N, head_dim)
        rope_sin = rope_sin[:, :self.head_dim].unsqueeze(0).unsqueeze(0)  # (1, 1, N, head_dim)

        q, k = apply_rotary_pos_emb(q, k, rope_cos, rope_sin)

        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)

        return x


class DiTBlock(nn.Module):
    """DiT block with adaptive layer norm and RoPE attention"""
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, hidden_size)
        )

        # Adaptive modulation
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c, rope_cos, rope_sin):
        # c: conditioning (timestep + class embedding)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c).chunk(6, dim=1)

        # Attention with RoPE
        x = x + gate_msa.unsqueeze(1) * self.attn(
            self.norm1(x) * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1),
            rope_cos, rope_sin
        )

        # MLP
        x = x + gate_mlp.unsqueeze(1) * self.mlp(
            self.norm2(x) * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        )

        return x


class FinalLayer(nn.Module):
    """Final layer to predict noise"""
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = self.norm_final(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        x = self.linear(x)
        return x


class DiT_Texture_RoPE(nn.Module):
    """
    Diffusion Transformer for Textures with Rotary Position Embeddings

    Supports variable resolution inference without interpolation tricks!
    """
    def __init__(
        self,
        img_size=128,
        patch_size=8,
        in_channels=3,
        hidden_size=384,
        depth=8,
        num_heads=6,
        mlp_ratio=4.0,
        num_classes=47
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.num_heads = num_heads

        # Patch embedding
        self.x_embedder = nn.Conv2d(in_channels, hidden_size, kernel_size=patch_size, stride=patch_size)

        # RoPE embeddings (no fixed sequence length!)
        self.rope = RotaryEmbedding(hidden_size // num_heads)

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
            DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio)
            for _ in range(depth)
        ])

        # Final layer
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)

        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize patch_embed like nn.Linear
        w = self.x_embedder.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.bias, 0)

        # Initialize timestep embedding MLP
        nn.init.normal_(self.t_embedder[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder[2].weight, std=0.02)

        # Zero-out adaLN modulation layers
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[1].bias, 0)

    def unpatchify(self, x):
        """Convert patches back to image"""
        c = self.out_channels
        p = self.patch_size
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def forward(self, x, t, y):
        """
        x: (N, C, H, W) tensor of spatial inputs (any resolution divisible by patch_size!)
        t: (N,) tensor of diffusion timesteps
        y: (N,) tensor of class labels
        """
        # Patch embedding
        x = self.x_embedder(x)  # (N, hidden_size, H/patch_size, W/patch_size)
        x = x.flatten(2).transpose(1, 2)  # (N, num_patches, hidden_size)

        # Get RoPE embeddings for current sequence length
        num_patches = x.shape[1]
        rope_cos, rope_sin = self.rope(num_patches)

        # Timestep embedding
        t_emb = self.t_embedder(self.timestep_embedding(t, x.shape[-1]))

        # Class embedding
        y_emb = self.y_embedder(y)

        # Combine conditioning
        c = t_emb + y_emb

        # Transformer blocks with RoPE
        for block in self.blocks:
            x = block(x, c, rope_cos, rope_sin)

        # Final layer
        x = self.final_layer(x, c)
        x = self.unpatchify(x)

        return x

    @staticmethod
    def timestep_embedding(timesteps, dim, max_period=10000):
        """Create sinusoidal timestep embeddings"""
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
