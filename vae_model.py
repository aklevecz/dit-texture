"""
Variational Autoencoder for Texture Compression
Based on Stable Diffusion VAE architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class ResnetBlock(nn.Module):
    """Residual block with group normalization"""
    def __init__(self, in_channels: int, out_channels: int = None, dropout: float = 0.0):
        super().__init__()
        out_channels = out_channels or in_channels
        
        self.norm1 = nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        
        self.norm2 = nn.GroupNorm(num_groups=32, num_channels=out_channels, eps=1e-6)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        
        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip = nn.Identity()
    
    def forward(self, x):
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        
        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)
        
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    """Self-attention block"""
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=32, num_channels=channels, eps=1e-6)
        self.q = nn.Conv2d(channels, channels, kernel_size=1)
        self.k = nn.Conv2d(channels, channels, kernel_size=1)
        self.v = nn.Conv2d(channels, channels, kernel_size=1)
        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1)
        self.scale = channels ** -0.5
    
    def forward(self, x):
        h_ = self.norm(x)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)
        
        # Compute attention
        b, c, h, w = q.shape
        q = q.reshape(b, c, h*w).permute(0, 2, 1)  # (b, hw, c)
        k = k.reshape(b, c, h*w)  # (b, c, hw)
        v = v.reshape(b, c, h*w).permute(0, 2, 1)  # (b, hw, c)
        
        attn = torch.bmm(q, k) * self.scale  # (b, hw, hw)
        attn = F.softmax(attn, dim=-1)
        
        out = torch.bmm(attn, v)  # (b, hw, c)
        out = out.permute(0, 2, 1).reshape(b, c, h, w)
        
        out = self.proj_out(out)
        return x + out


class Downsample(nn.Module):
    """Downsampling with conv"""
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)
    
    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    """Upsampling with conv"""
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
    
    def forward(self, x):
        x = F.interpolate(x, scale_factor=2.0, mode='nearest')
        return self.conv(x)


class Encoder(nn.Module):
    """VAE Encoder - downsamples by 8x"""
    def __init__(
        self,
        in_channels: int = 3,
        channels: int = 128,
        channel_mult: Tuple[int] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        latent_channels: int = 4,
        dropout: float = 0.0
    ):
        super().__init__()
        
        # Initial conv
        self.conv_in = nn.Conv2d(in_channels, channels, kernel_size=3, padding=1)
        
        # Downsampling
        self.down_blocks = nn.ModuleList()
        in_ch = channels
        
        for i, mult in enumerate(channel_mult):
            out_ch = channels * mult
            
            # Residual blocks
            for _ in range(num_res_blocks):
                self.down_blocks.append(ResnetBlock(in_ch, out_ch, dropout))
                in_ch = out_ch
            
            # Downsample (except last)
            if i != len(channel_mult) - 1:
                self.down_blocks.append(Downsample(in_ch))
        
        # Middle
        self.mid_block1 = ResnetBlock(in_ch, in_ch, dropout)
        self.mid_attn = AttentionBlock(in_ch)
        self.mid_block2 = ResnetBlock(in_ch, in_ch, dropout)
        
        # Output
        self.norm_out = nn.GroupNorm(num_groups=32, num_channels=in_ch, eps=1e-6)
        self.conv_out = nn.Conv2d(in_ch, 2 * latent_channels, kernel_size=3, padding=1)
    
    def forward(self, x):
        # Input: (b, 3, 256, 256)
        h = self.conv_in(x)
        
        # Downsample
        for block in self.down_blocks:
            h = block(h)
        
        # Middle
        h = self.mid_block1(h)
        h = self.mid_attn(h)
        h = self.mid_block2(h)
        
        # Output
        h = self.norm_out(h)
        h = F.silu(h)
        h = self.conv_out(h)
        # Output: (b, 8, 32, 32) - will be split into mean and logvar
        
        return h


class Decoder(nn.Module):
    """VAE Decoder - upsamples by 8x"""
    def __init__(
        self,
        out_channels: int = 3,
        channels: int = 128,
        channel_mult: Tuple[int] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        latent_channels: int = 4,
        dropout: float = 0.0
    ):
        super().__init__()
        
        # Input
        in_ch = channels * channel_mult[-1]
        self.conv_in = nn.Conv2d(latent_channels, in_ch, kernel_size=3, padding=1)
        
        # Middle
        self.mid_block1 = ResnetBlock(in_ch, in_ch, dropout)
        self.mid_attn = AttentionBlock(in_ch)
        self.mid_block2 = ResnetBlock(in_ch, in_ch, dropout)
        
        # Upsampling
        self.up_blocks = nn.ModuleList()
        
        for i, mult in enumerate(reversed(channel_mult)):
            out_ch = channels * mult
            
            # Residual blocks
            for _ in range(num_res_blocks + 1):
                self.up_blocks.append(ResnetBlock(in_ch, out_ch, dropout))
                in_ch = out_ch
            
            # Upsample (except last)
            if i != len(channel_mult) - 1:
                self.up_blocks.append(Upsample(in_ch))
        
        # Output
        self.norm_out = nn.GroupNorm(num_groups=32, num_channels=in_ch, eps=1e-6)
        self.conv_out = nn.Conv2d(in_ch, out_channels, kernel_size=3, padding=1)
    
    def forward(self, z):
        # Input: (b, 4, 32, 32)
        h = self.conv_in(z)
        
        # Middle
        h = self.mid_block1(h)
        h = self.mid_attn(h)
        h = self.mid_block2(h)
        
        # Upsample
        for block in self.up_blocks:
            h = block(h)
        
        # Output
        h = self.norm_out(h)
        h = F.silu(h)
        h = self.conv_out(h)
        # Output: (b, 3, 256, 256)
        
        return h


class TextureVAE(nn.Module):
    """
    Variational Autoencoder for Texture Compression
    
    Compresses 256x256x3 images to 32x32x4 latent space (8x downsampling)
    """
    def __init__(
        self,
        in_channels: int = 3,
        channels: int = 128,
        channel_mult: Tuple[int] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        latent_channels: int = 4,
        dropout: float = 0.0
    ):
        super().__init__()
        
        self.encoder = Encoder(
            in_channels=in_channels,
            channels=channels,
            channel_mult=channel_mult,
            num_res_blocks=num_res_blocks,
            latent_channels=latent_channels,
            dropout=dropout
        )
        
        self.decoder = Decoder(
            out_channels=in_channels,
            channels=channels,
            channel_mult=channel_mult,
            num_res_blocks=num_res_blocks,
            latent_channels=latent_channels,
            dropout=dropout
        )
        
        self.latent_channels = latent_channels
        
        # Learnable scaling factor for latent space
        self.register_buffer('latent_scale', torch.tensor(0.18215))
    
    def encode(self, x):
        """Encode image to latent distribution"""
        h = self.encoder(x)
        mean, logvar = torch.chunk(h, 2, dim=1)
        return mean, logvar
    
    def decode(self, z):
        """Decode latent to image"""
        z = z / self.latent_scale
        return self.decoder(z)
    
    def reparameterize(self, mean, logvar):
        """Reparameterization trick with numerical stability"""
        # Clamp logvar to prevent numerical overflow in exp
        logvar = torch.clamp(logvar, -30.0, 20.0)
        std = torch.exp(0.5 * logvar)
        # Clamp std to prevent extreme values
        std = torch.clamp(std, 0.0, 10.0)
        eps = torch.randn_like(std)
        return mean + eps * std
    
    def forward(self, x, sample_posterior=True):
        """
        Forward pass
        
        Args:
            x: Input image (b, 3, 256, 256)
            sample_posterior: If True, sample from posterior. If False, use mean.
        
        Returns:
            recon: Reconstructed image
            mean: Posterior mean
            logvar: Posterior log variance
        """
        mean, logvar = self.encode(x)
        
        if sample_posterior:
            z = self.reparameterize(mean, logvar)
        else:
            z = mean
        
        z = z * self.latent_scale
        recon = self.decode(z)
        
        return recon, mean, logvar
    
    def encode_to_latent(self, x):
        """Encode image to scaled latent (for diffusion training)"""
        mean, _ = self.encode(x)
        return mean * self.latent_scale
    
    def get_last_layer(self):
        """Get last layer for adaptive weight balancing"""
        return self.decoder.conv_out.weight


def test_vae():
    """Test VAE architecture"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    vae = TextureVAE(
        in_channels=3,
        channels=128,
        channel_mult=(1, 2, 4, 4),
        num_res_blocks=2,
        latent_channels=4
    ).to(device)
    
    print(f"VAE parameters: {sum(p.numel() for p in vae.parameters()):,}")
    
    # Test forward pass
    x = torch.randn(2, 3, 256, 256).to(device)
    recon, mean, logvar = vae(x)
    
    print(f"\nInput shape: {x.shape}")
    print(f"Latent mean shape: {mean.shape}")
    print(f"Latent logvar shape: {logvar.shape}")
    print(f"Reconstruction shape: {recon.shape}")
    
    # Test encoding to latent
    z = vae.encode_to_latent(x)
    print(f"Encoded latent shape: {z.shape}")
    
    # Test decoding
    recon2 = vae.decode(z)
    print(f"Decoded shape: {recon2.shape}")


if __name__ == '__main__':
    test_vae()
