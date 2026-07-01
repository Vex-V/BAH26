"""Convolutional VAE for LDMVFI Phase 1.

Encodes a (1, 256, 256) frame to a (latent_channels, 32, 32) latent (8x
downscale) and decodes back. Trained with reconstruction (L1) + KL.

(A pretrained Stable-Diffusion VAE was tried as a training-free alternative --
see git history / conversation -- but its natural-image pretraining doesn't
transfer to single-channel TIR: frozen reconstruction PSNR was ~19 dB, and
fine-tuning it to a usable PSNR needed gradient checkpointing + ~84 min/epoch
on an 8GB GPU, slower end-to-end than training this VAE from scratch.)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def gn(c):
    return nn.GroupNorm(num_groups=min(32, c), num_channels=c)


class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.norm1 = gn(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1)
        self.norm2 = gn(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class Encoder(nn.Module):
    def __init__(self, in_ch=1, base=64, latent_ch=4):
        super().__init__()
        self.conv_in = nn.Conv2d(in_ch, base, 3, 1, 1)
        # three 2x downsamples -> /8
        self.down = nn.ModuleList([
            nn.Sequential(ResBlock(base, base), nn.Conv2d(base, base, 3, 2, 1)),
            nn.Sequential(ResBlock(base, 2 * base), nn.Conv2d(2 * base, 2 * base, 3, 2, 1)),
            nn.Sequential(ResBlock(2 * base, 4 * base), nn.Conv2d(4 * base, 4 * base, 3, 2, 1)),
        ])
        self.mid = ResBlock(4 * base, 4 * base)
        self.norm_out = gn(4 * base)
        # outputs mean and logvar (2 * latent_ch)
        self.conv_out = nn.Conv2d(4 * base, 2 * latent_ch, 3, 1, 1)

    def forward(self, x):
        h = self.conv_in(x)
        for blk in self.down:
            h = blk(h)
        h = self.mid(h)
        h = self.conv_out(F.silu(self.norm_out(h)))
        mean, logvar = torch.chunk(h, 2, dim=1)
        logvar = torch.clamp(logvar, -30.0, 20.0)
        return mean, logvar


class Decoder(nn.Module):
    def __init__(self, out_ch=1, base=64, latent_ch=4):
        super().__init__()
        self.conv_in = nn.Conv2d(latent_ch, 4 * base, 3, 1, 1)
        self.mid = ResBlock(4 * base, 4 * base)
        self.up = nn.ModuleList([
            nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                          ResBlock(4 * base, 2 * base)),
            nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                          ResBlock(2 * base, base)),
            nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                          ResBlock(base, base)),
        ])
        self.norm_out = gn(base)
        self.conv_out = nn.Conv2d(base, out_ch, 3, 1, 1)

    def forward(self, z):
        h = self.conv_in(z)
        h = self.mid(h)
        for blk in self.up:
            h = blk(h)
        h = self.conv_out(F.silu(self.norm_out(h)))
        return torch.sigmoid(h)   # frames are in [0, 1]


class VAE(nn.Module):
    def __init__(self, in_ch=1, base=64, latent_ch=4):
        super().__init__()
        self.encoder = Encoder(in_ch, base, latent_ch)
        self.decoder = Decoder(in_ch, base, latent_ch)
        self.latent_ch = latent_ch

    @staticmethod
    def reparameterize(mean, logvar):
        std = torch.exp(0.5 * logvar)
        return mean + std * torch.randn_like(std)

    def encode(self, x, sample=True):
        mean, logvar = self.encoder(x)
        z = self.reparameterize(mean, logvar) if sample else mean
        return z, mean, logvar

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z, mean, logvar = self.encode(x, sample=True)
        recon = self.decode(z)
        return recon, mean, logvar


def kl_divergence(mean, logvar):
    """KL( N(mean, var) || N(0, I) ), averaged over the batch."""
    return -0.5 * torch.mean(
        torch.sum(1 + logvar - mean.pow(2) - logvar.exp(), dim=[1, 2, 3])
    )
