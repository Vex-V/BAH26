"""Two-phase LDMVFI training.

Phase 1 (autoencoder): train the VAE on individual frames.
    python src/models/ldmvfi/train_ldmvfi.py --phase autoencoder
Precompute (optional, auto-run before diffusion): encode all triplets to latents
once with the frozen VAE so the diffusion U-Net trains without re-encoding.
    python src/models/ldmvfi/train_ldmvfi.py --phase precompute
Phase 2 (diffusion): train the conditional U-Net on the cached latents.
    python src/models/ldmvfi/train_ldmvfi.py --phase diffusion
Use --phase both to run autoencoder -> precompute -> diffusion sequentially.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.common import list_processed, load_processed              # noqa: E402
from src.data.dataset import build_dataloader, LatentDataset       # noqa: E402
from src.models.ldmvfi.autoencoder import VAE, kl_divergence       # noqa: E402
from src.models.ldmvfi.unet import CondUNet                        # noqa: E402
from src.models.ldmvfi.diffusion import GaussianDiffusion, EMA     # noqa: E402


def latent_dir_for(cfg):
    """Where cached latents live (defaults to <processed_dir>_latents)."""
    ld = cfg["data"].get("latent_dir")
    if ld:
        return ROOT / ld
    return ROOT / (cfg["data"]["processed_dir"].rstrip("/\\") + "_latents")


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve_device(cfg):
    device = cfg["hardware"]["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable -> CPU")
        device = "cpu"
    if device == "cuda":
        # Fixed-size inputs (256x256 frames / 32x32 latents) -> let cuDNN autotune
        # the fastest kernels and allow TF32 matmuls. Both are free speedups.
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return device


def amp_enabled(cfg, device):
    return cfg["hardware"].get("precision", 32) == 16 and device == "cuda"


# ─────────────────────────── Phase 1: VAE ───────────────────────────
def train_autoencoder(cfg, device):
    ae = cfg["autoencoder"]
    frame_keys = ae.get("frame_keys")   # e.g. ["gt"] to train on 1 frame/triplet
    loader = build_dataloader(cfg["data"]["processed_dir"], "train",
                              batch_size=ae["batch_size"], single_frame=True,
                              num_workers=cfg["data"]["num_workers"],
                              pin_memory=cfg["data"]["pin_memory"],
                              frame_keys=frame_keys)
    val_loader = build_dataloader(cfg["data"]["processed_dir"], "val",
                                  batch_size=ae["batch_size"], single_frame=True,
                                  num_workers=cfg["data"]["num_workers"],
                                  pin_memory=cfg["data"]["pin_memory"],
                                  frame_keys=frame_keys)

    model = VAE(in_ch=cfg["model"]["input_channels"],
                base=cfg["model"]["base_channels"],
                latent_ch=ae["latent_channels"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(ae["learning_rate"]))
    rec_w = ae["loss"]["reconstruction_weight"]
    kl_w = ae["loss"]["kl_weight"]
    clip = ae.get("grad_clip", 1.0)
    use_amp = amp_enabled(cfg, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = ROOT / ae["checkpoint_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    for epoch in range(ae["epochs"]):
        model.train()
        pbar = tqdm(loader, desc=f"[AE] Epoch {epoch + 1}/{ae['epochs']}")
        for x in pbar:
            x = x.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                recon, mean, logvar = model(x)
                rec = F.l1_loss(recon, x)
                # kl_divergence sums over the ~4096 latent dims, while rec is a
                # per-pixel MEAN (~0.2). Raw KL (~400 at init) therefore dwarfs
                # rec by ~20x, so the optimizer just drives KL->0: posterior
                # collapse, the decoder outputs the constant mean image, and
                # rec_l1 stalls at the "predict the average" baseline (~0.10 /
                # ~15 K). Normalizing KL per latent-dim puts it on rec's scale so
                # kl_weight actually balances the two (verified: recovers
                # rec_l1 ~0.016 vs 0.085 collapsed on a single-batch overfit).
                kl = kl_divergence(mean, logvar) / mean[0].numel()
                loss = rec_w * rec + kl_w * kl
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            pbar.set_postfix(rec=f"{rec.item():.4f}", kl=f"{kl.item():.4f}")

        # Validation reconstruction.
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            vrec = np.mean([F.l1_loss(model(x.to(device, non_blocking=True))[0],
                                      x.to(device, non_blocking=True)).item()
                            for x in val_loader])
        print(f"  [AE val] recon L1 = {vrec:.5f}")
        torch.save({"state_dict": model.state_dict(), "config": ae},
                   ckpt_dir / "last.pt")
        if vrec < best_val:
            best_val = vrec
            torch.save({"state_dict": model.state_dict(), "config": ae},
                       ckpt_dir / "best.pt")
            print(f"  -> new best VAE (L1={best_val:.5f})")

    print(f"Phase 1 done. Best recon L1={best_val:.5f}. Checkpoints: {ckpt_dir}")


# ───────────────── Precompute latents (frozen VAE, once) ─────────────────
def _load_frozen_vae(cfg, device):
    ae = cfg["autoencoder"]
    ae_ckpt = ROOT / ae["checkpoint_dir"] / "best.pt"
    if not ae_ckpt.exists():
        raise FileNotFoundError(
            f"VAE checkpoint not found at {ae_ckpt}. Run --phase autoencoder first.")
    vae = VAE(in_ch=cfg["model"]["input_channels"],
              base=cfg["model"]["base_channels"],
              latent_ch=ae["latent_channels"]).to(device).eval()
    vae.load_state_dict(
        torch.load(ae_ckpt, map_location=device, weights_only=False)["state_dict"])
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae


@torch.no_grad()
def precompute_latents(cfg, device, splits=("train",), enc_batch=32):
    """Encode every triplet's frames to mean latents once and cache them.

    Deterministic (frozen VAE, sample=False) -> identical to what the diffusion
    loop would recompute each epoch, so this does not change results. Diffusion
    then trains ~3-4x faster because it skips the 3 VAE encodes per step.
    """
    vae = _load_frozen_vae(cfg, device)
    use_amp = amp_enabled(cfg, device)
    latent_root = latent_dir_for(cfg)
    proc = ROOT / cfg["data"]["processed_dir"]

    for split in splits:
        files = list_processed(proc / split)
        out = latent_root / split
        out.mkdir(parents=True, exist_ok=True)
        print(f"Precomputing latents: {split} ({len(files)} triplets) -> {out}")
        for i in tqdm(range(0, len(files), enc_batch)):
            chunk = files[i:i + enc_batch]
            samples = [load_processed(f) for f in chunk]
            f0 = torch.stack([s["input_0"] for s in samples]).to(device)
            f1 = torch.stack([s["input_1"] for s in samples]).to(device)
            gt = torch.stack([s["gt"] for s in samples]).to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                z0 = vae.encode(f0, sample=False)[0]
                z1 = vae.encode(f1, sample=False)[0]
                zgt = vae.encode(gt, sample=False)[0]
            z0 = z0.float().cpu().numpy().astype(np.float16)
            z1 = z1.float().cpu().numpy().astype(np.float16)
            zgt = zgt.float().cpu().numpy().astype(np.float16)
            for j, f in enumerate(chunk):
                np.savez_compressed(out / (f.stem + ".npz"),
                                    z0=z0[j], z1=z1[j], zgt=zgt[j])
    del vae
    if device == "cuda":
        torch.cuda.empty_cache()
    print(f"Latents cached at {latent_root}")


# ─────────────────────── Phase 2: Diffusion U-Net ───────────────────────
def train_diffusion(cfg, device, resume=False, resume_ckpt=None, resume_epoch=None):
    ae = cfg["autoencoder"]
    df = cfg["diffusion"]

    # Train directly on cached latents (encode once, not every epoch).
    latent_root = latent_dir_for(cfg)
    train_latents = latent_root / "train"
    if not train_latents.exists() or not any(train_latents.glob("*.npz")):
        print("No cached latents found; precomputing (one-time)...")
        precompute_latents(cfg, device, splits=("train",))

    ds = LatentDataset(latent_root, "train", augment=True)
    nw = cfg["data"]["num_workers"]
    dl_kwargs = dict(batch_size=df["batch_size"], shuffle=True, num_workers=nw,
                     pin_memory=cfg["data"]["pin_memory"], drop_last=True)
    if nw > 0:
        dl_kwargs.update(persistent_workers=True, prefetch_factor=4)
    loader = DataLoader(ds, **dl_kwargs)

    unet = CondUNet(latent_ch=ae["latent_channels"]).to(device)
    diffusion = GaussianDiffusion(timesteps=df["timesteps"],
                                  schedule=df["beta_schedule"],
                                  beta_start=df["beta_start"],
                                  beta_end=df["beta_end"]).to(device)
    opt = torch.optim.AdamW(unet.parameters(), lr=float(df["learning_rate"]),
                            weight_decay=float(df.get("weight_decay", 0.0)))
    ema = EMA(unet, decay=df["ema_decay"])
    clip = df.get("grad_clip", 1.0)
    use_amp = amp_enabled(cfg, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = ROOT / df["checkpoint_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ── Resume from a prior run (e.g. after a crash) ──
    start_epoch = 0
    if resume or resume_ckpt:
        ck_path = Path(resume_ckpt) if resume_ckpt else (ckpt_dir / "last.pt")
        if not ck_path.is_absolute():
            ck_path = ROOT / ck_path
        if not ck_path.exists():
            raise FileNotFoundError(f"--resume: no checkpoint at {ck_path}")
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        unet.load_state_dict(ck["state_dict"])
        if "ema" in ck:                       # continue the EMA, don't restart it
            ema.shadow = {k: v.to(device) for k, v in ck["ema"].items()}
        if "optimizer" in ck:                 # AdamW momentum (absent in pre-crash ckpts)
            opt.load_state_dict(ck["optimizer"])
        # Epoch counter: prefer the value stored in the checkpoint; fall back to
        # --resume-epoch (needed for old checkpoints saved before epoch tracking).
        start_epoch = resume_epoch if resume_epoch is not None else int(ck.get("epoch", 0))
        note = "" if "optimizer" in ck else " (optimizer state absent -> fresh; recovers in a few steps)"
        print(f"Resuming diffusion from {ck_path} at epoch {start_epoch}/{df['epochs']}{note}")
        if start_epoch >= df["epochs"]:
            print("  start_epoch >= target epochs; nothing to do. "
                  "Raise diffusion.epochs to train further.")

    def _save(path, epoch_done):
        torch.save({"state_dict": unet.state_dict(), "ema": ema.shadow,
                    "optimizer": opt.state_dict(), "epoch": epoch_done,
                    "config": df}, path)

    for epoch in range(start_epoch, df["epochs"]):
        unet.train()
        pbar = tqdm(loader, desc=f"[Diff] Epoch {epoch + 1}/{df['epochs']}")
        for z0, z1, zgt in pbar:
            z0 = z0.to(device, non_blocking=True)
            z1 = z1.to(device, non_blocking=True)
            zgt = zgt.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = diffusion.p_losses(unet, zgt, z0, z1)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(unet.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            ema.update(unet)
            pbar.set_postfix(mse=f"{loss.item():.4f}")

        _save(ckpt_dir / "last.pt", epoch + 1)   # written every epoch -> crash-safe
        if (epoch + 1) % 10 == 0:
            _save(ckpt_dir / f"epoch_{epoch + 1}.pt", epoch + 1)

    _save(ckpt_dir / "best.pt", df["epochs"])
    print(f"Phase 2 done. Checkpoints: {ckpt_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ldmvfi_config_10min.yaml")
    ap.add_argument("--phase",
                    choices=["autoencoder", "precompute", "diffusion", "both"],
                    default="both")
    ap.add_argument("--resume", action="store_true",
                    help="Resume diffusion from <checkpoint_dir>/last.pt.")
    ap.add_argument("--resume-ckpt", default=None,
                    help="Resume diffusion from an explicit checkpoint path.")
    ap.add_argument("--resume-epoch", type=int, default=None,
                    help="Epoch to resume at (needed for pre-crash checkpoints that "
                         "don't store the epoch number).")
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = resolve_device(cfg)

    if args.phase in ("autoencoder", "both"):
        train_autoencoder(cfg, device)
    # After training (or on explicit request) refresh the latent cache so it is
    # never stale w.r.t. the VAE. `both` always regenerates; standalone
    # `diffusion` reuses an existing cache (or builds one if missing).
    if args.phase in ("precompute", "both"):
        precompute_latents(cfg, device, splits=("train",))
    if args.phase in ("diffusion", "both"):
        train_diffusion(cfg, device, resume=args.resume,
                        resume_ckpt=args.resume_ckpt, resume_epoch=args.resume_epoch)


if __name__ == "__main__":
    main()
