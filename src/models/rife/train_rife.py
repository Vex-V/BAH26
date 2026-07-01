"""Train RIFE for satellite TIR midpoint interpolation (t = 0.5).

    python src/models/rife/train_rife.py --config configs/rife_config_10min.yaml

Loads triplets of (input_0, input_1, gt) and trains the model to predict gt.
Loss = L1 + perceptual. Validation tracks PSNR; the best checkpoint is saved.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.data.dataset import build_dataloader            # noqa: E402
from src.models.rife.rife_model import RIFE              # noqa: E402
from src.models.losses import VGGPerceptualLoss          # noqa: E402


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def psnr_from_mse(mse):
    return 10.0 * np.log10(1.0 / max(mse, 1e-12))


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    mses = []
    for f0, f1, gt in loader:
        f0, f1, gt = f0.to(device), f1.to(device), gt.to(device)
        pred = model(f0, f1)["pred"]
        mses.append(F.mse_loss(pred, gt).item())
    model.train()
    mean_mse = float(np.mean(mses)) if mses else 1.0
    return psnr_from_mse(mean_mse), mean_mse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/rife_config_10min.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)

    device = cfg["hardware"]["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable -> falling back to CPU")
        device = "cpu"
    use_amp = cfg["hardware"].get("precision", 32) == 16 and device == "cuda"

    if device == "cuda":
        # Inputs are fixed 256x256, so let cuDNN autotune the fastest conv
        # kernels once, and allow TF32 matmuls — both are large free speedups.
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_loader = build_dataloader(
        cfg["data"]["processed_dir"], "train",
        batch_size=cfg["training"]["batch_size"],
        augment=cfg["data"]["augmentation"]["random_flip"],
        num_workers=cfg["data"]["num_workers"],
        pin_memory=cfg["data"]["pin_memory"],
    )
    val_loader = build_dataloader(
        cfg["data"]["processed_dir"], "val",
        batch_size=cfg["training"]["batch_size"], augment=False,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=cfg["data"]["pin_memory"],
    )

    model = RIFE(in_ch=cfg["model"]["input_channels"]).to(device)

    if cfg["model"].get("load_pretrained"):
        pp = ROOT / cfg["model"]["pretrained_path"]
        if pp.exists():
            sd = torch.load(pp, map_location="cpu", weights_only=False)
            sd = sd.get("state_dict", sd)
            missing, unexpected = model.load_state_dict(sd, strict=False)
            print(f"Loaded pretrained (strict=False): "
                  f"{len(missing)} missing, {len(unexpected)} unexpected")
        else:
            print(f"Pretrained weights not found at {pp}; training from scratch")

    # Optional torch.compile for a faster fused graph. The compiled module
    # shares parameters with `model`, so we keep `model` for clean checkpoint
    # keys + eager validation and train through `train_model`.
    train_model = model
    if device == "cuda" and cfg["hardware"].get("compile", False):
        # torch.compile is LAZY — it compiles on the first forward, so failures
        # surface mid-training, not here. suppress_errors makes Dynamo fall back
        # to eager on any compile failure (e.g. a missing/broken Triton+MSVC
        # toolchain on Windows) instead of crashing the run.
        # NB: alias the import so it doesn't rebind the name `torch` as a local.
        import torch._dynamo as _dynamo
        _dynamo.config.suppress_errors = True
        train_model = torch.compile(model)
        print("torch.compile enabled (auto-falls back to eager if the Inductor/Triton "
              "build fails; needs the MSVC toolchain on Windows)")

    perceptual = VGGPerceptualLoss().to(device)
    opt = torch.optim.AdamW(model.parameters(),
                            lr=cfg["training"]["learning_rate"],
                            weight_decay=cfg["training"]["weight_decay"])
    sched = CosineAnnealingLR(opt, T_max=cfg["training"]["epochs"],
                              eta_min=cfg["training"].get("min_learning_rate", 1e-6))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    l1_w = cfg["training"]["loss"]["l1_weight"]
    perc_w = cfg["training"]["loss"]["perceptual_weight"]
    clip = cfg["training"].get("grad_clip", 1.0)

    ckpt_dir = ROOT / cfg["logging"]["checkpoint_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_psnr = -1.0
    global_step = 0
    last_perc = 0.0

    for epoch in range(cfg["training"]["epochs"]):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg['training']['epochs']}")
        for f0, f1, gt in pbar:
            f0 = f0.to(device, non_blocking=True)
            f1 = f1.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)
            # Perceptual loss every other step — VGG16 is ~a third of step cost
            # and the 0.01-weighted term tolerates being applied at half rate.
            do_perc = (global_step % 2 == 0)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = train_model(f0, f1)["pred"]
                l1 = F.l1_loss(pred, gt)
                loss = l1_w * l1
                if do_perc:
                    perc = perceptual(pred, gt)
                    loss = loss + perc_w * perc
                    last_perc = perc.item()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            global_step += 1
            pbar.set_postfix(l1=f"{l1.item():.4f}", perc=f"{last_perc:.3f}")
        sched.step()

        if (epoch + 1) % cfg["evaluation"]["eval_every_n_epochs"] == 0:
            val_psnr, val_mse = validate(model, val_loader, device)
            print(f"  [val] PSNR={val_psnr:.2f} dB  MSE={val_mse:.5f}")
            torch.save({"epoch": epoch, "state_dict": model.state_dict()},
                       ckpt_dir / "last.pt")
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                torch.save({"epoch": epoch, "psnr": float(val_psnr),
                            "state_dict": model.state_dict()},
                           ckpt_dir / "best.pt")
                print(f"  -> new best ({best_psnr:.2f} dB) saved")

    print(f"Training complete. Best val PSNR: {best_psnr:.2f} dB")
    print(f"Checkpoints in {ckpt_dir}")


if __name__ == "__main__":
    main()
