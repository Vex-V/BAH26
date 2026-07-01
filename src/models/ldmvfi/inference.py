"""LDMVFI inference: encode boundary frames, DDIM-sample the target latent, decode.

Used by src/evaluate/compare.py and src/visualize/build_site.py.
"""
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.models.ldmvfi.autoencoder import VAE                       # noqa: E402
from src.models.ldmvfi.unet import CondUNet                         # noqa: E402
from src.models.ldmvfi.diffusion import GaussianDiffusion           # noqa: E402


class LDMVFISampler:
    def __init__(self, config_path="configs/ldmvfi_config_10min.yaml", device="cuda",
                 use_ema=True):
        with open(ROOT / config_path) as f:
            cfg = yaml.safe_load(f)
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = device
        self.cfg = cfg
        ae, df = cfg["autoencoder"], cfg["diffusion"]
        self.latent_ch = ae["latent_channels"]
        self.ddim_steps = cfg["inference"]["ddim_steps"]
        self.ddim_eta = cfg["inference"]["ddim_eta"]

        self.vae = VAE(in_ch=cfg["model"]["input_channels"],
                       base=cfg["model"]["base_channels"],
                       latent_ch=self.latent_ch).to(device).eval()
        self.vae.load_state_dict(
            torch.load(ROOT / ae["checkpoint_dir"] / "best.pt",
                       map_location=device, weights_only=False)["state_dict"])

        self.unet = CondUNet(latent_ch=self.latent_ch).to(device).eval()
        ck = torch.load(ROOT / df["checkpoint_dir"] / "best.pt",
                        map_location=device, weights_only=False)
        state = ck["ema"] if (use_ema and "ema" in ck) else ck["state_dict"]
        self.unet.load_state_dict(state)

        self.diffusion = GaussianDiffusion(
            timesteps=df["timesteps"], schedule=df["beta_schedule"],
            beta_start=df["beta_start"], beta_end=df["beta_end"]).to(device)

    @torch.no_grad()
    def interpolate(self, frame0, frame1):
        """frame0, frame1: (B,1,H,W) tensors in [0,1] -> predicted midpoint (B,1,H,W)."""
        f0 = frame0.to(self.device)
        f1 = frame1.to(self.device)
        z0, _, _ = self.vae.encode(f0, sample=False)
        z1, _, _ = self.vae.encode(f1, sample=False)
        shape = (f0.shape[0], self.latent_ch, z0.shape[-2], z0.shape[-1])
        z = self.diffusion.ddim_sample(self.unet, z0, z1, shape,
                                       steps=self.ddim_steps, eta=self.ddim_eta,
                                       device=self.device)
        return self.vae.decode(z).clamp(0, 1)
