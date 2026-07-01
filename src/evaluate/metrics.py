"""Image-quality metrics for frame interpolation.

All inputs are single-channel arrays in [0, 1] (normalized brightness
temperature). Physical-unit metrics (MSE, BT-RMSE) are computed by
denormalizing to Kelvin internally.

Heavy/optional dependencies (lpips, piqa, torch) are imported lazily so the
core metrics (PSNR, SSIM, MSE, BT-RMSE) run with only numpy + scikit-image.
"""
import sys
from pathlib import Path

import numpy as np
from skimage.metrics import peak_signal_noise_ratio as sk_psnr
from skimage.metrics import structural_similarity as sk_ssim

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import BT_RANGE  # noqa: E402

# Lazily-initialized perceptual models (loaded once on first use).
_LPIPS_MODEL = None
_FSIM_METRIC = None


def psnr(pred, gt):
    return float(sk_psnr(gt, pred, data_range=1.0))


def ssim(pred, gt):
    return float(sk_ssim(gt, pred, data_range=1.0))


def mse_kelvin(pred, gt):
    """MSE in physical units (Kelvin^2)."""
    diff = (pred - gt) * BT_RANGE
    return float(np.mean(diff ** 2))


def bt_rmse(pred, gt):
    """Root-mean-square brightness-temperature error in Kelvin (primary metric)."""
    return float(np.sqrt(mse_kelvin(pred, gt)))


def _to_rgb_tensor(arr):
    import torch
    t = torch.from_numpy(np.asarray(arr, dtype=np.float32))
    t = t.reshape(1, 1, *t.shape[-2:])      # (1,1,H,W)
    return t.repeat(1, 3, 1, 1)             # replicate to 3 channels


def lpips_distance(pred, gt):
    """Perceptual LPIPS distance (AlexNet). Lower is better. Returns NaN if unavailable."""
    global _LPIPS_MODEL
    try:
        import torch
        import lpips
        if _LPIPS_MODEL is None:
            _LPIPS_MODEL = lpips.LPIPS(net="alex", verbose=False)
            _LPIPS_MODEL.eval()
        with torch.no_grad():
            # LPIPS expects inputs in [-1, 1].
            p = _to_rgb_tensor(pred) * 2 - 1
            g = _to_rgb_tensor(gt) * 2 - 1
            return float(_LPIPS_MODEL(p, g).item())
    except Exception:
        return float("nan")


def fsim(pred, gt):
    """Feature-similarity index via piqa. Higher is better. Returns NaN if unavailable."""
    global _FSIM_METRIC
    try:
        import torch
        from piqa import FSIM
        if _FSIM_METRIC is None:
            _FSIM_METRIC = FSIM().eval()
        with torch.no_grad():
            p = _to_rgb_tensor(pred).clamp(0, 1)
            g = _to_rgb_tensor(gt).clamp(0, 1)
            return float(_FSIM_METRIC(p, g).item())
    except Exception:
        return float("nan")


def compute_all_metrics(pred, gt, include_perceptual=True):
    """Return a dict of all metrics for one (pred, gt) pair of [0,1] arrays."""
    pred = np.asarray(pred, dtype=np.float32).squeeze()
    gt = np.asarray(gt, dtype=np.float32).squeeze()
    out = {
        "psnr": psnr(pred, gt),
        "ssim": ssim(pred, gt),
        "mse_k": mse_kelvin(pred, gt),
        "bt_rmse": bt_rmse(pred, gt),
    }
    if include_perceptual:
        out["lpips"] = lpips_distance(pred, gt)
        out["fsim"] = fsim(pred, gt)
    return out
