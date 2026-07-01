"""Gaussian diffusion process (DDPM training, DDIM sampling) in latent space.

The model predicts epsilon (noise). Conditioning latents z0, z1 are passed
through to the U-Net at every step.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_beta_schedule(schedule, timesteps, beta_start=1e-4, beta_end=2e-2):
    if schedule == "linear":
        return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)
    if schedule == "cosine":
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
        alphas_cumprod = torch.cos(((x / timesteps) + 0.008) / 1.008 * np.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clamp(betas, 0, 0.999)
    raise ValueError(f"Unknown beta schedule: {schedule}")


class GaussianDiffusion(nn.Module):
    def __init__(self, timesteps=1000, schedule="linear",
                 beta_start=1e-4, beta_end=2e-2):
        super().__init__()
        self.timesteps = timesteps
        betas = make_beta_schedule(schedule, timesteps, beta_start, beta_end)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas_cumprod", alphas_cumprod.float())
        self.register_buffer("sqrt_acp", torch.sqrt(alphas_cumprod).float())
        self.register_buffer("sqrt_one_minus_acp",
                             torch.sqrt(1.0 - alphas_cumprod).float())

    def _gather(self, buf, t, shape):
        out = buf.gather(0, t)
        return out.reshape(t.shape[0], *([1] * (len(shape) - 1)))

    def q_sample(self, z0, t, noise=None):
        """Forward diffusion: add noise to a clean latent at timestep t."""
        if noise is None:
            noise = torch.randn_like(z0)
        a = self._gather(self.sqrt_acp, t, z0.shape)
        b = self._gather(self.sqrt_one_minus_acp, t, z0.shape)
        return a * z0 + b * noise

    def p_losses(self, model, z_target, z0_cond, z1_cond):
        """Standard DDPM epsilon-prediction MSE loss."""
        b = z_target.shape[0]
        t = torch.randint(0, self.timesteps, (b,), device=z_target.device)
        noise = torch.randn_like(z_target)
        z_noisy = self.q_sample(z_target, t, noise)
        pred_noise = model(z_noisy, t, z0_cond, z1_cond)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def ddim_sample(self, model, z0_cond, z1_cond, shape, steps=50, eta=0.0,
                    device="cuda"):
        """Deterministic (eta=0) DDIM sampling from pure noise."""
        z = torch.randn(shape, device=device)
        ts = torch.linspace(self.timesteps - 1, 0, steps,
                            dtype=torch.long, device=device)
        for i in range(steps):
            t = ts[i]
            t_batch = torch.full((shape[0],), int(t), device=device, dtype=torch.long)
            acp_t = self.alphas_cumprod[t]
            pred_noise = model(z, t_batch, z0_cond, z1_cond)
            # Predicted clean latent.
            z0_pred = (z - torch.sqrt(1 - acp_t) * pred_noise) / torch.sqrt(acp_t)
            if i == steps - 1:
                z = z0_pred
                break
            t_next = ts[i + 1]
            acp_next = self.alphas_cumprod[t_next]
            sigma = eta * torch.sqrt(
                (1 - acp_next) / (1 - acp_t) * (1 - acp_t / acp_next)
            )
            dir_zt = torch.sqrt(torch.clamp(1 - acp_next - sigma ** 2, min=0.0)) * pred_noise
            z = torch.sqrt(acp_next) * z0_pred + dir_zt
            if eta > 0:
                z = z + sigma * torch.randn_like(z)
        return z


class EMA:
    """Exponential moving average of model parameters."""

    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def copy_to(self, model):
        model.load_state_dict(self.shadow, strict=True)
