"""Build a self-contained interactive comparison site for the GOES-19 VFI models.

Generates PNGs for N test triplets across 4 "models":
  original  - the real frames (t, t+gap ground truth, t+2*gap)
  tvl1      - TV-L1 optical-flow baseline prediction of the midpoint
  rife      - RIFE prediction
  diffusion - LDMVFI (latent diffusion) prediction
plus a manifest.json the front-end (index.html / app.js) reads.

Everything runs on CPU by default so it never competes with a GPU training run.
Diffusion + VAE weights are loaded from the snapshot copies under
outputs/site_snapshot/ (so an in-progress diffusion retrain can freely overwrite
outputs/checkpoints/ldmvfi_diff_10min/best.pt without corrupting this run).

    python src/visualize/build_site.py                    # 10 triplets, CPU
    python src/visualize/build_site.py --n 10 --device cpu
Re-run the diffusion step alone after a retrain to refresh those images:
    python src/visualize/build_site.py --only diffusion --diff-ckpt outputs/checkpoints/ldmvfi_diff_10min/best.pt
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.common import list_processed, load_processed          # noqa: E402
from src.evaluate.metrics import compute_all_metrics           # noqa: E402

SITE_DIR = ROOT / "site"                 # deployable static site (Vercel root)
IMG_DIR = SITE_DIR / "images"
GAP_MIN = 10

# Shared disclaimer appended to every model description — these are prototype
# models, not production systems.
PROTOTYPE_NOTE = (
    "<p class='proto'><b>Prototype disclaimer.</b> This is a research prototype, "
    "not a production model. It was trained on only ~7 days of data with a "
    "heavily reduced, laptop-friendly schedule (fewer epochs, small batch size, "
    "a compact network, single GPU). Outputs are <b>not ideal</b> — expect blur, "
    "ghosting, or artifacts — and are meant to illustrate the approach and enable "
    "relative comparison between methods, not to be used operationally.</p>"
)


def save_gray(arr, path, upscale=2):
    """Save a [0,1] single-channel array as an 8-bit grayscale PNG."""
    a = np.clip(np.asarray(arr, dtype=np.float32).squeeze(), 0, 1)
    img = Image.fromarray((a * 255).round().astype(np.uint8), mode="L")
    if upscale and upscale != 1:
        img = img.resize((img.width * upscale, img.height * upscale), Image.NEAREST)
    img.save(path)


def pick_triplets(n):
    files = list_processed(ROOT / "data" / "processed_10min" / "test")
    if not files:
        raise FileNotFoundError("No 10-min test triplets found.")
    # Evenly spaced across the test set for variety (different weather scenes).
    idx = np.linspace(0, len(files) - 1, n).round().astype(int)
    return [files[i] for i in idx]


def metrics_line(pred, gt):
    m = compute_all_metrics(pred, gt, include_perceptual=False)
    return {"psnr": round(m["psnr"], 2), "ssim": round(m["ssim"], 4),
            "bt_rmse": round(m["bt_rmse"], 2)}


# ─────────────────────────── model runners (CPU) ───────────────────────────
def run_tvl1(triplet_frames):
    from src.models.tvl1.tvl1_interpolator import TVL1Interpolator
    interp = TVL1Interpolator()
    return [interp.interpolate(f0, f1, t=0.5) for (f0, _gt, f1) in triplet_frames]


def run_rife(triplet_frames, device, ckpt):
    import torch
    from src.models.rife.rife_model import RIFE
    model = RIFE(in_ch=1).to(device).eval()
    state = torch.load(ROOT / ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["state_dict"])
    preds = []
    with torch.no_grad():
        for (f0, _gt, f1) in triplet_frames:
            t0 = torch.from_numpy(f0)[None, None].float().to(device)
            t1 = torch.from_numpy(f1)[None, None].float().to(device)
            preds.append(model(t0, t1)["pred"].squeeze().cpu().numpy())
    return preds


def run_diffusion(triplet_frames, device, ae_ckpt, diff_ckpt, cfg):
    import torch
    from src.models.ldmvfi.autoencoder import VAE
    from src.models.ldmvfi.unet import CondUNet
    from src.models.ldmvfi.diffusion import GaussianDiffusion
    ae, df, inf = cfg["autoencoder"], cfg["diffusion"], cfg["inference"]

    vae = VAE(in_ch=cfg["model"]["input_channels"], base=cfg["model"]["base_channels"],
              latent_ch=ae["latent_channels"]).to(device).eval()
    vae.load_state_dict(torch.load(ROOT / ae_ckpt, map_location=device,
                                   weights_only=False)["state_dict"])
    unet = CondUNet(latent_ch=ae["latent_channels"]).to(device).eval()
    ck = torch.load(ROOT / diff_ckpt, map_location=device, weights_only=False)
    unet.load_state_dict(ck["ema"] if "ema" in ck else ck["state_dict"])
    diffusion = GaussianDiffusion(timesteps=df["timesteps"], schedule=df["beta_schedule"],
                                  beta_start=df["beta_start"], beta_end=df["beta_end"]).to(device)

    preds = []
    with torch.no_grad():
        for (f0, _gt, f1) in triplet_frames:
            t0 = torch.from_numpy(f0)[None, None].float().to(device)
            t1 = torch.from_numpy(f1)[None, None].float().to(device)
            z0, _, _ = vae.encode(t0, sample=False)
            z1, _, _ = vae.encode(t1, sample=False)
            shape = (1, ae["latent_channels"], z0.shape[-2], z0.shape[-1])
            z = diffusion.ddim_sample(unet, z0, z1, shape, steps=inf["ddim_steps"],
                                      eta=inf["ddim_eta"], device=device)
            preds.append(vae.decode(z).clamp(0, 1).squeeze().cpu().numpy())
    return preds


# ─────────────────────────── descriptions ───────────────────────────
def descriptions():
    return {
        "original": (
            "<h2>Original — GOES-19 ABI Channel 13 (Ground Truth)</h2>"
            "<p><b>What you're looking at.</b> Each image is a 256&times;256 km-scale patch of "
            "thermal-infrared satellite imagery from <b>GOES-19</b>, NOAA's newest geostationary "
            "weather satellite parked over the Americas. The channel is <b>ABI Band 13 "
            "(10.35&nbsp;&micro;m, the &ldquo;clean&rdquo; longwave IR window)</b>, whose pixel value is "
            "the <b>brightness temperature</b> of whatever the sensor sees — cloud top or surface.</p>"
            "<p><b>Grayscale mapping.</b> Values are brightness temperature clipped to 180&ndash;330&nbsp;K "
            "and scaled to [0,1]. <b>Bright = warm</b> (land/ocean surface, ~300&nbsp;K); "
            "<b>dark = cold</b> (high cloud tops of deep convection, down to ~190&nbsp;K). "
            "So the dark streaks and blobs are clouds; the bright background is clear-sky surface.</p>"
            "<p><b>Source &amp; cadence.</b> Public NOAA archive "
            "<code>s3://noaa-goes19/ABI-L2-CMIPC/</code> (CONUS domain, 2&nbsp;km resolution, "
            "a full scan every <b>5&nbsp;minutes</b>). Frames were parsed, sorted by scan time, "
            "clipped/normalized, and tiled into 256&times;256 patches with variance filtering "
            "(clear-sky patches sub-sampled so the models aren't dominated by empty scenes).</p>"
            "<p><b>The task.</b> These are <b>10-minute-gap triplets</b>: the left and right frames "
            "(<code>t</code> and <code>t+20&nbsp;min</code>) are the model <i>inputs</i>; the middle "
            "frame (<code>t+10&nbsp;min</code>) is the real <b>ground truth</b> each model must "
            "predict. Temporal interpolation like this doubles the effective frame rate — useful for "
            "smoother nowcasting animations of storm development.</p>"
            "<p class='proto'><b>Note.</b> The Original frames on this tab are real satellite data. "
            "The other three tabs show <b>prototype</b> model predictions of the middle frame — see "
            "each tab for how close (or not) they get, and why.</p>"
        ),
        "tvl1": (
            "<h2>TV-L1 — Classical Optical-Flow Baseline</h2>"
            "<p><b>Idea.</b> No learning at all. Estimate the dense motion field between the two "
            "input frames with <b>TV-L1 optical flow</b> (total-variation regularized, L1 data term), "
            "then warp both frames halfway along that motion and blend. It's the honest "
            "&ldquo;classical computer vision&rdquo; yardstick every learned model should beat.</p>"
            "<p><b>How the midpoint is built.</b> Compute forward flow F<sub>0&rarr;1</sub> and "
            "backward flow F<sub>1&rarr;0</sub>, quadratically split them to <code>t=0.5</code> "
            "(Super-SloMo-style), backward-warp each input to the midpoint, then linearly blend.</p>"
            "<p><b>Settings.</b> OpenCV <code>DualTVL1OpticalFlow</code> — scales=7, warps=5, "
            "&tau;=0.25, &lambda;=0.15, &theta;=0.3. Runs on CPU; <b>no training, no weights</b>.</p>"
            "<p><b>Expected behavior.</b> Sharp where motion is simple and smooth, but it "
            "<i>ghosts</i> and smears where clouds form, dissipate, or move non-rigidly — exactly the "
            "regime satellite convection lives in.</p>"
            + PROTOTYPE_NOTE
        ),
        "rife": (
            "<h2>RIFE — Real-time Intermediate Flow Estimation</h2>"
            "<p><b>Idea.</b> A learned frame-interpolation network. <b>IFNet</b> directly estimates the "
            "intermediate motion (rather than the boundary-to-boundary flow TV-L1 uses), warps the two "
            "inputs to the midpoint, and a <b>context-guided U-Net</b> refines the blended result to fix "
            "warping errors and fill disocclusions.</p>"
            "<p><b>Adaptation.</b> The reference RIFE is RGB (3-channel); here it's rebuilt for a "
            "<b>single thermal-IR channel</b>. It is the strongest pixel-accuracy model in this study.</p>"
            "<p><b>Training.</b> Dataset <code>data/processed_10min</code> (10-min-gap triplets) &bull; "
            "100 epochs &bull; batch 16 &bull; AdamW, lr 1e-4 with cosine anneal &rarr; 1e-6, weight "
            "decay 1e-4 &bull; loss = L1 + 0.01&times;VGG-perceptual &bull; mixed-precision (AMP) on an "
            "RTX&nbsp;4060.</p>"
            "<p><b>Expected behavior.</b> Highest PSNR/SSIM and the cleanest large-scale structure; "
            "can still slightly blur the finest cloud texture because L1 rewards &ldquo;safe&rdquo; "
            "averaging.</p>"
            + PROTOTYPE_NOTE
        ),
        "diffusion": (
            "<h2>Diffusion — LDMVFI (Latent Diffusion for VFI)</h2>"
            "<p><b>Idea.</b> Generate the middle frame instead of warping it. A <b>convolutional VAE</b> "
            "compresses each 256&times;256 frame to a 32&times;32&times;4 latent (8&times; downscale); a "
            "<b>conditional U-Net</b> then runs a denoising-diffusion process <i>in that latent space</i>, "
            "conditioned on the two boundary-frame latents, and the VAE decodes the result back to a "
            "frame.</p>"
            "<p><b>VAE.</b> Trained from scratch on the TIR frames (a pretrained Stable-Diffusion VAE was "
            "tried and rejected — its natural-image latent space gave only ~19&nbsp;dB reconstruction on "
            "brightness-temperature data). base 64 &bull; 4-channel latent &bull; 40 epochs &bull; batch "
            "16 &bull; AdamW lr 1e-4 &bull; L1 reconstruction + a <b>per-dimension-normalized KL</b> "
            "(weight 0.01) — the normalization fixes a posterior-collapse bug where the raw summed KL "
            "swamped reconstruction and the decoder output a flat mean image.</p>"
            "<p><b>Diffusion U-Net.</b> base 128 &bull; 1000-step linear noise schedule &bull; trained on "
            "cached latents &bull; batch 16 &bull; AdamW lr 2e-5 &bull; EMA 0.9999. Inference uses "
            "<b>DDIM, 50 steps</b> from pure noise, conditioned on the boundary latents.</p>"
            "<p><b>Results (200-epoch model).</b> On 80 held-out test triplets it reaches "
            "<b>~33.3&nbsp;dB&nbsp;PSNR / 3.40&nbsp;K&nbsp;BT-RMSE</b> — a large jump from the initial "
            "40-epoch model (~27.7&nbsp;dB, which showed hallucinated texture and lost to naive "
            "frame-averaging). It now sits within ~1&nbsp;dB of the VAE's own reconstruction ceiling "
            "(~34.3&nbsp;dB) and slightly edges naive averaging on error, with the artifacts gone. It "
            "still trails RIFE on pixel accuracy — as expected: latent diffusion trades a little PSNR "
            "for perceptual detail, and the whole pipeline is hard-capped by that VAE ceiling, which is "
            "now the main remaining limiter.</p>"
            + PROTOTYPE_NOTE
        ),
    }


# ─────────────────────────── main ───────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--only", default=None,
                    choices=["original", "tvl1", "rife", "diffusion"],
                    help="Regenerate only one model's images (reuses existing manifest).")
    ap.add_argument("--config", default="configs/ldmvfi_config_10min.yaml")
    ap.add_argument("--ae-ckpt", default="outputs/site_snapshot/ae_best_snapshot.pt")
    ap.add_argument("--diff-ckpt", default="outputs/site_snapshot/diff_best_snapshot.pt")
    ap.add_argument("--rife-ckpt", default="outputs/checkpoints/rife_10min/best.pt")
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load((ROOT / args.config).read_text())

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    files = pick_triplets(args.n)
    print(f"Selected {len(files)} test triplets; device={args.device}")

    # Load raw frames once.
    frames = []
    for f in files:
        s = load_processed(f)
        frames.append((s["input_0"].numpy().squeeze(),
                       s["gt"].numpy().squeeze(),
                       s["input_1"].numpy().squeeze()))

    # Existing manifest (for --only refreshes).
    manifest_path = SITE_DIR / "manifest.json"
    if args.only and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    else:
        manifest = {"generated": datetime.now().isoformat(timespec="seconds"),
                    "gap_min": GAP_MIN, "n": len(files),
                    "descriptions": descriptions(), "models": {}}

    def want(name):
        return args.only is None or args.only == name

    # ---- original (always cheap; also underpins the input panels of model tabs) ----
    if want("original") or "original" not in manifest["models"]:
        trips = []
        for i, (f0, gt, f1) in enumerate(frames):
            save_gray(f0, IMG_DIR / f"t{i:02d}_input0.png")
            save_gray(gt, IMG_DIR / f"t{i:02d}_gt.png")
            save_gray(f1, IMG_DIR / f"t{i:02d}_input1.png")
            trips.append({
                "left": f"images/t{i:02d}_input0.png",
                "mid": f"images/t{i:02d}_gt.png",
                "right": f"images/t{i:02d}_input1.png",
                "left_label": "t = 0 min  (input)",
                "mid_label": "t = +10 min  (ground truth)",
                "right_label": "t = +20 min  (input)",
            })
        manifest["models"]["original"] = {"label": "Original", "triplets": trips}
        print("  original: wrote 3 x", len(frames), "frames")

    def add_model(name, label, preds):
        trips = []
        for i, ((f0, gt, f1), pred) in enumerate(zip(frames, preds)):
            save_gray(pred, IMG_DIR / f"t{i:02d}_{name}.png")
            trips.append({
                "left": f"images/t{i:02d}_input0.png",
                "mid": f"images/t{i:02d}_{name}.png",
                "right": f"images/t{i:02d}_input1.png",
                "gt": f"images/t{i:02d}_gt.png",
                "left_label": "t = 0 min  (input)",
                "mid_label": "t = +10 min  (predicted)",
                "right_label": "t = +20 min  (input)",
                "metrics": metrics_line(pred, gt),
            })
        manifest["models"][name] = {"label": label, "triplets": trips}

    if want("tvl1"):
        print("  tvl1: running...")
        add_model("tvl1", "TV-L1", run_tvl1(frames))
    if want("rife"):
        rp = ROOT / args.rife_ckpt
        if rp.exists():
            print("  rife: running...")
            add_model("rife", "RIFE", run_rife(frames, args.device, args.rife_ckpt))
        else:
            print(f"  rife: SKIPPED (no checkpoint at {rp})")
    if want("diffusion"):
        print("  diffusion: running (DDIM 50 steps x", len(frames), "on", args.device, ")...")
        add_model("diffusion", "Diffusion",
                  run_diffusion(frames, args.device, args.ae_ckpt, args.diff_ckpt, cfg))

    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {manifest_path}")
    print(f"Open {SITE_DIR / 'index.html'} in a browser (or serve the folder).")


if __name__ == "__main__":
    main()
