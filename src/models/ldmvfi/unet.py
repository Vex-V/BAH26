"""Conditional U-Net for latent diffusion (LDMVFI Phase 2).

Operates on (latent_ch, 32, 32) latents. The noisy target latent is channel-
concatenated with the two boundary-frame latents (z0, z1) as conditioning, and
a sinusoidal timestep embedding is injected into every residual block. The
network predicts the noise added to the target latent (standard DDPM epsilon).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def gn(c):
    return nn.GroupNorm(num_groups=min(32, c), num_channels=c)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, temb_dim):
        super().__init__()
        self.norm1 = gn(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1)
        self.temb = nn.Linear(temb_dim, cout)
        self.norm2 = gn(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb(F.silu(temb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class CondUNet(nn.Module):
    def __init__(self, latent_ch=4, base=128, temb_dim=512):
        super().__init__()
        in_ch = latent_ch * 3   # noisy target + z0 + z1
        self.temb_mlp = nn.Sequential(
            nn.Linear(base, temb_dim), nn.SiLU(), nn.Linear(temb_dim, temb_dim)
        )
        self.temb_base = base

        self.conv_in = nn.Conv2d(in_ch, base, 3, 1, 1)
        # Encoder
        self.d1 = ResBlock(base, base, temb_dim)
        self.down1 = nn.Conv2d(base, base, 3, 2, 1)            # 32 -> 16
        self.d2 = ResBlock(base, 2 * base, temb_dim)
        self.down2 = nn.Conv2d(2 * base, 2 * base, 3, 2, 1)    # 16 -> 8
        # Bottleneck
        self.m1 = ResBlock(2 * base, 2 * base, temb_dim)
        self.m2 = ResBlock(2 * base, 2 * base, temb_dim)
        # Decoder
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")  # 8 -> 16
        self.u2 = ResBlock(2 * base + 2 * base, 2 * base, temb_dim)
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")  # 16 -> 32
        self.u1 = ResBlock(2 * base + base, base, temb_dim)
        self.norm_out = gn(base)
        self.conv_out = nn.Conv2d(base, latent_ch, 3, 1, 1)

    def forward(self, z_noisy, t, z0, z1):
        temb = self.temb_mlp(timestep_embedding(t, self.temb_base))
        x = torch.cat([z_noisy, z0, z1], dim=1)
        h0 = self.conv_in(x)
        h1 = self.d1(h0, temb)
        h2 = self.d2(self.down1(h1), temb)
        hm = self.m2(self.m1(self.down2(h2), temb), temb)
        h = self.u2(torch.cat([self.up2(hm), h2], dim=1), temb)
        h = self.u1(torch.cat([self.up1(h), h1], dim=1), temb)
        return self.conv_out(F.silu(self.norm_out(h)))
