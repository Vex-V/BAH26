"""Shared constants and helpers used across the project."""
from pathlib import Path

import numpy as np

# Project root = two levels up from this file (src/common.py -> src -> root)
ROOT = Path(__file__).resolve().parents[1]

# Brightness-temperature normalization range (Kelvin).
# Must match src/data/preprocess.py.
BT_MIN = 180.0
BT_MAX = 330.0
BT_RANGE = BT_MAX - BT_MIN  # 150.0


def normalize_bt(bt):
    """Kelvin brightness temperature -> [0, 1]."""
    bt = np.clip(bt, BT_MIN, BT_MAX)
    return (bt - BT_MIN) / BT_RANGE


def denormalize_bt(x):
    """[0, 1] -> Kelvin brightness temperature."""
    return x * BT_RANGE + BT_MIN


# ─── Processed-sample I/O ───
# Triplets are stored as zlib-compressed .npz with float16 arrays to keep the
# dataset small (see preprocess.py). Each array has shape (1, 256, 256).
def list_processed(directory):
    """Sorted list of processed triplet files (.npz preferred, .pt legacy)."""
    directory = Path(directory)
    files = sorted(directory.glob("*.npz"))
    if not files:
        files = sorted(directory.glob("*.pt"))  # backward compatibility
    return files


def load_processed(path, keys=None):
    """Load one triplet -> dict of float32 torch tensors.

    ``keys`` restricts which arrays are read. For .npz this matters a lot: NpzFile
    decompresses lazily per array, so requesting a single key (as FrameDataset
    does) decompresses 1 array instead of all 3 — ~3x less CPU per sample.
    """
    import torch
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as z:
            ks = keys if keys is not None else z.files
            return {k: torch.from_numpy(z[k].astype(np.float32)) for k in ks}
    d = torch.load(path, weights_only=True)
    return {k: d[k] for k in keys} if keys is not None else d
