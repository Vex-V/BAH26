"""TV-L1 optical-flow interpolation baseline (no training required).

Algorithm (midpoint, t = 0.5):
  1. Forward flow  F_{0->1} and backward flow F_{1->0} via TV-L1.
  2. Approximate intermediate flows F_{t->0}, F_{t->1}.
  3. Backward-warp frame0 by F_{t->0} and frame1 by F_{t->1}.
  4. Linear blend: (1-t) * warped0 + t * warped1.

Run as a script to interpolate every test triplet and dump per-frame metrics:
    python src/models/tvl1/tvl1_interpolator.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

# Make `src` importable when run directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.common import denormalize_bt  # noqa: E402


def _make_tvl1(nscales=7, warps=5, tau=0.25, lambda_=0.15, theta=0.3):
    """Create a TV-L1 optical-flow estimator, with graceful fallbacks."""
    if cv2 is None:
        raise ImportError("opencv is required: pip install opencv-contrib-python-headless")
    if hasattr(cv2, "optflow") and hasattr(cv2.optflow, "DualTVL1OpticalFlow_create"):
        tvl1 = cv2.optflow.DualTVL1OpticalFlow_create()
        tvl1.setScalesNumber(nscales)
        tvl1.setWarpingsNumber(warps)
        tvl1.setTau(tau)
        tvl1.setLambda(lambda_)
        tvl1.setTheta(theta)
        return ("tvl1", tvl1)
    if hasattr(cv2, "DualTVL1OpticalFlow_create"):
        return ("tvl1", cv2.DualTVL1OpticalFlow_create())
    # Last resort: dense Farneback (still gives a usable baseline).
    return ("farneback", None)


def _calc_flow(estimator, a, b):
    kind, obj = estimator
    if kind == "tvl1":
        return obj.calc(a, b, None)
    return cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 5, 21, 5, 7, 1.5, 0)


def _warp(img, flow):
    """Backward-warp `img` by `flow` (flow maps output coords -> source coords)."""
    h, w = img.shape
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32),
                                 np.arange(h, dtype=np.float32))
    map_x = grid_x + flow[..., 0]
    map_y = grid_y + flow[..., 1]
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


class TVL1Interpolator:
    def __init__(self, nscales=7, warps=5, tau=0.25, lambda_=0.15, theta=0.3):
        self.estimator = _make_tvl1(nscales, warps, tau, lambda_, theta)

    def interpolate(self, frame0, frame1, t=0.5):
        """Interpolate the frame at time `t` from two [0,1] float arrays."""
        f0 = np.asarray(frame0, dtype=np.float32).squeeze()
        f1 = np.asarray(frame1, dtype=np.float32).squeeze()

        u0 = np.clip(f0 * 255.0, 0, 255).astype(np.uint8)
        u1 = np.clip(f1 * 255.0, 0, 255).astype(np.uint8)

        flow_fwd = _calc_flow(self.estimator, u0, u1)   # F_{0->1}
        flow_bwd = _calc_flow(self.estimator, u1, u0)   # F_{1->0}

        # Quadratic split of the boundary flows to time t (Jiang et al., SuperSloMo).
        f_t0 = -(1 - t) * t * flow_fwd + (t * t) * flow_bwd
        f_t1 = ((1 - t) ** 2) * flow_fwd - t * (1 - t) * flow_bwd

        w0 = _warp(f0, f_t0)
        w1 = _warp(f1, f_t1)

        out = (1 - t) * w0 + t * w1
        return np.clip(out, 0.0, 1.0).astype(np.float32)


def _evaluate_testset(processed_dir, out_dir, limit=None):
    from src.common import list_processed, load_processed
    from src.evaluate.metrics import compute_all_metrics

    test_dir = Path(processed_dir) / "test"
    files = list_processed(test_dir)
    if limit:
        files = files[:limit]
    if not files:
        print(f"No test triplets in {test_dir}. Run preprocess.py first.")
        return

    interp = TVL1Interpolator()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_frame = []
    for i, fp in enumerate(files):
        s = load_processed(fp)
        f0 = s["input_0"].squeeze().numpy()
        f1 = s["input_1"].squeeze().numpy()
        gt = s["gt"].squeeze().numpy()

        pred = interp.interpolate(f0, f1, t=0.5)
        m = compute_all_metrics(pred, gt)
        m["file"] = fp.name
        per_frame.append(m)
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(files)} processed")

    keys = [k for k in per_frame[0] if k != "file"]
    summary = {k: float(np.mean([d[k] for d in per_frame])) for k in keys}
    out = {"model": "tvl1", "n": len(per_frame), "summary": summary,
           "per_frame": per_frame}
    (out_dir / "tvl1_metrics.json").write_text(json.dumps(out, indent=2))
    print("TV-L1 test summary:")
    for k, v in summary.items():
        print(f"  {k:10s}: {v:.4f}")
    print(f"Saved -> {out_dir / 'tvl1_metrics.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed_dir", default="data/processed_10min")
    ap.add_argument("--out_dir", default="outputs/metrics")
    ap.add_argument("--limit", type=int, default=None,
                    help="Only evaluate the first N test triplets (quick check)")
    args = ap.parse_args()
    _evaluate_testset(args.processed_dir, args.out_dir, args.limit)


if __name__ == "__main__":
    main()
