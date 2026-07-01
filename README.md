# Satellite Frame Interpolation (GOES-19 ABI C13)

Generate intermediate frames between consecutive geostationary satellite
captures to enhance temporal resolution. Three models are trained and compared
on GOES-19 ABI Channel 13 (10.35 µm TIR), then transferred to INSAT-3DS TIR-1.

**Task**: given frames at *t* and *t+Δ*, predict the midpoint frame and validate
against the real intermediate capture.

> **Note on the data**: the download script pulls GOES-19 **`ABI-L2-CMIPC`
> (CONUS, 5-min cadence)**, not Full Disk. The models here target the **10-minute
> gap** dataset: triplets are `(t, t+10 min ground-truth, t+20 min)` — i.e. the
> inputs are 20 min apart and the model predicts the `t = 0.5` midpoint, doubling
> temporal resolution from 20→10 min. These live in `data/processed_10min/` and
> use the `*_10min` configs. (The 5-min variant was dropped as too easy — the
> larger gap is more discriminative between models.)

## Models

| Model    | Type       | Training | Notes |
|----------|------------|----------|-------|
| TV-L1    | classical optical flow | none (inference only) | `src/models/tvl1` |
| RIFE     | deep flow-based VFI    | ~100 epochs | `src/models/rife` |
| LDMVFI   | latent diffusion       | VAE then diffusion | `src/models/ldmvfi` |

The RIFE and LDMVFI networks are **self-contained 1-channel implementations**
(adapted for single TIR band) rather than clones of the reference repos, so they
run without external checkouts. To warm-start RIFE from RGB weights, drop a
checkpoint at `pretrained/RIFE_trained_model/flownet.pkl` and set
`model.load_pretrained: true` in `configs/rife_config_10min.yaml`.

## Setup

```bash
python -m venv venv && source venv/bin/activate    # Windows: venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Pipeline

```bash
# 1. Download ~7 days of GOES-19 C13 (CONUS) into data/raw/
python src/data/download_goes.py

# 2. Preprocess .nc -> 256x256 triplet patches (10-min gap) in data/processed_10min/
python src/data/preprocess.py --gap-min 10

# 3. TV-L1 baseline (no training) — writes outputs/metrics/tvl1_metrics.json
python src/models/tvl1/tvl1_interpolator.py

# 4. Train RIFE (uses configs/rife_config_10min.yaml by default)
python src/models/rife/train_rife.py

# 5. Train LDMVFI (VAE -> latent cache -> diffusion U-Net, in one command)
python src/models/ldmvfi/train_ldmvfi.py --phase both
#    (resume a crashed diffusion run: --phase diffusion --resume)

# 6. Evaluate all models + generate report figures (CSV/JSON + bar charts + grid)
python src/evaluate/compare.py --models tvl1 rife ldmvfi

# 7. (optional) build the interactive comparison site (see site/README.md)
python src/visualize/build_site.py --n 10 --device cuda

# 8. INSAT-3DS transfer (manual MOSDAC download required)
python src/data/download_insat.py --inspect data/insat/<file>.h5
```

The scripts default to the 10-min dataset/configs and matching `*_10min`
checkpoint directories, so the commands above work as-is after step 2.

Tip: every script accepts `--limit N` where applicable for a fast smoke test on
a handful of samples before committing to full runs.

## Data format

Each processed sample is a **zlib-compressed `.npz`** holding three **float16**
arrays in `[0, 1]`, shape `(1, 256, 256)`:

```python
{"input_0": frame_t, "input_1": frame_t+2, "gt": frame_t+1}
```

Load via the shared helpers in `src/common.py` — `list_processed(dir)` and
`load_processed(path)` (returns float32 torch tensors; also reads legacy `.pt`).
Normalization: `BT[K] -> clip([180, 330]) -> (BT - 180) / 150`; inverse via
`denormalize_bt`.

**Disk footprint.** To keep the train split at a few GB instead of ~90 GB, the
preprocessor: stores **float16 + compressed** (`~3x`), uses **non-overlapping
triplets** (`--triplet-step 3`, so no frame is saved more than once, `~3x`), and
**non-overlapping patch tiling** (`--stride 256`, `~1.5x`). Pass `--triplet-step 1`
/ `--stride 224` for the denser (larger) dataset, or `--limit N --max-patches K`
for a quick smoke run.

## Metrics

PSNR, SSIM (on `[0,1]`), MSE & **BT-RMSE** (Kelvin — the primary physical
metric), LPIPS and FSIM. See `src/evaluate/metrics.py`. LPIPS/FSIM degrade
gracefully (return `NaN`) if `lpips`/`piqa` are not installed.

## Layout

```
src/
  data/      download_goes.py  preprocess.py  download_insat.py  dataset.py
  models/
    tvl1/    tvl1_interpolator.py
    rife/    IFNet.py  refine.py  rife_model.py  train_rife.py
    ldmvfi/  autoencoder.py  unet.py  diffusion.py  inference.py  train_ldmvfi.py
    losses.py
  evaluate/  metrics.py  compare.py
  visualize/ build_site.py    # generates the static comparison site in site/
  common.py
configs/     data_config.yaml  rife_config_10min.yaml  ldmvfi_config_10min.yaml
site/        static comparison viewer (deployed separately to Vercel; git-ignored
             from this repo — see site/README.md)
```

## Interactive comparison site

`site/` is a self-contained static site (HTML/CSS/JS + pre-rendered PNGs) that
lets you browse test triplets and compare all model predictions side by side.
It's git-ignored from this repo and meant to be deployed on its own; see
`site/README.md` for local preview and Vercel deployment.
