"""U-Net model for DDPM"""

import math
import torch
import torch.nn as nn


def timestep_embedding(timesteps, dim, max_period=10000):
    """
    Sinusoidal timestep embedding
    
    Args:
        timesteps: Timestep tensor [B]
        dim: Embedding dimension
        max_period: Maximum period of sinusoids
    
    Returns:
        Embedding tensor [B, dim]
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, device=timesteps.device).float() / half
    )
    args = timesteps[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    
    return emb


class ResBlock(nn.Module):
    """Residual block with timestep modulation"""
    
    def __init__(self, in_ch, out_ch, t_dim, dropout=0.0):
        super().__init__()
        
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        
        # Timestep projection
        self.time_proj = nn.Linear(t_dim, out_ch)
        
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.act2 = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        
        # Skip connection
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
    
    def forward(self, x, t_emb):
        h = self.conv1(self.act1(self.norm1(x)))
        h = h + self.time_proj(t_emb)[:, :, None, None]
        h = self.conv2(self.dropout(self.act2(self.norm2(h))))
        return h + self.skip(x)


class SimpleUNet(nn.Module):
    """Simplified U-Net for DDPM noise prediction"""
    
    def __init__(self, in_channels=3, base=64, t_dim=256, dropout=0.0):
        super().__init__()
        
        self.t_dim = t_dim
        
        # Timestep MLP
        self.time_mlp = nn.Sequential(
            nn.Linear(t_dim, t_dim),
            nn.SiLU(),
            nn.Linear(t_dim, t_dim)
        )
        
        # Input
        self.in_conv = nn.Conv2d(in_channels, base, kernel_size=3, padding=1)
        
        # Encoder: 64 -> 128 -> 256
        self.down1 = ResBlock(base, base, t_dim, dropout)
        self.downsample1 = nn.Conv2d(base, base * 2, kernel_size=4, stride=2, padding=1)
        
        self.down2 = ResBlock(base * 2, base * 2, t_dim, dropout)
        self.downsample2 = nn.Conv2d(base * 2, base * 4, kernel_size=4, stride=2, padding=1)
        
        self.down3 = ResBlock(base * 4, base * 4, t_dim, dropout)
        
        # Bottleneck
        self.mid1 = ResBlock(base * 4, base * 4, t_dim, dropout)
        self.mid2 = ResBlock(base * 4, base * 4, t_dim, dropout)
        
        # Decoder: 256 -> 128 -> 64
        self.upsample2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=4, stride=2, padding=1)
        self.up2 = ResBlock(base * 4, base * 2, t_dim, dropout)
        
        self.upsample1 = nn.ConvTranspose2d(base * 2, base, kernel_size=4, stride=2, padding=1)
        self.up1 = ResBlock(base * 2, base, t_dim, dropout)
        
        # Output
        self.out_norm = nn.GroupNorm(8, base)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(base, in_channels, kernel_size=3, padding=1)
    
    def forward(self, x, t):
        """
        Args:
            x: Input image [B, C, H, W]
            t: Timestep [B]
        
        Returns:
            Predicted noise [B, C, H, W]
        """
        # Timestep embedding
        t_emb = timestep_embedding(t, self.t_dim)
        t_emb = self.time_mlp(t_emb)
        
        # Encoder
        x0 = self.in_conv(x)
        
        h1 = self.down1(x0, t_emb)
        d1 = self.downsample1(h1)
        
        h2 = self.down2(d1, t_emb)
        d2 = self.downsample2(h2)
        
        h3 = self.down3(d2, t_emb)
        
        # Bottleneck
        m = self.mid1(h3, t_emb)
        m = self.mid2(m, t_emb)
        
        # Decoder with skip connections
        u2 = self.upsample2(m)
        u2 = torch.cat([u2, h2], dim=1)
        u2 = self.up2(u2, t_emb)
        
        u1 = self.upsample1(u2)
        u1 = torch.cat([u1, h1], dim=1)
        u1 = self.up1(u1, t_emb)
        
        # Output
        out = self.out_conv(self.out_act(self.out_norm(u1)))
        return out
