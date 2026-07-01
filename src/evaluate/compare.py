"""Cross-model evaluation and report generation.

Runs TV-L1, RIFE and LDMVFI (whichever are available) over the test set,
computes all metrics per frame, writes CSV + JSON summaries, and renders
comparison figures.

    python src/evaluate/compare.py --models tvl1 rife ldmvfi
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.common import denormalize_bt, list_processed, load_processed  # noqa: E402
from src.evaluate.metrics import compute_all_metrics       # noqa: E402

METRIC_KEYS = ["psnr", "ssim", "mse_k", "bt_rmse", "lpips", "fsim"]


# ─────────────────────────── model runners ───────────────────────────
def _load_test(processed_dir, limit=None):
    files = list_processed(Path(processed_dir) / "test")
    if limit:
        files = files[:limit]
    return files


def run_tvl1(files, device):
    from src.models.tvl1.tvl1_interpolator import TVL1Interpolator
    interp = TVL1Interpolator()

    def predict(f0, f1):
        return interp.interpolate(f0.squeeze().numpy(), f1.squeeze().numpy(), t=0.5)
    return predict


def run_rife(files, device, ckpt="outputs/checkpoints/rife_10min/best.pt"):
    from src.models.rife.rife_model import RIFE
    model = RIFE(in_ch=1).to(device).eval()
    ck = ROOT / ckpt
    if not ck.exists():
        raise FileNotFoundError(f"RIFE checkpoint missing: {ck}")
    model.load_state_dict(
        torch.load(ck, map_location=device, weights_only=False)["state_dict"])

    @torch.no_grad()
    def predict(f0, f1):
        f0 = f0.unsqueeze(0).to(device)
        f1 = f1.unsqueeze(0).to(device)
        return model(f0, f1)["pred"].squeeze().cpu().numpy()
    return predict


def run_ldmvfi(files, device, config="configs/ldmvfi_config_10min.yaml"):
    from src.models.ldmvfi.inference import LDMVFISampler
    sampler = LDMVFISampler(config_path=config, device=device)

    @torch.no_grad()
    def predict(f0, f1):
        out = sampler.interpolate(f0.unsqueeze(0), f1.unsqueeze(0))
        return out.squeeze().cpu().numpy()
    return predict


def build_specs(args):
    """Return an ordered list of (label, factory) where factory(files, device)
    builds a predict(f0, f1) callable. Lets the same test set be scored against
    TV-L1, LDMVFI, the default RIFE, and any number of extra labeled RIFE
    checkpoints (e.g. a 5-min and a 10-min model side by side)."""
    specs = []
    for name in args.models:
        if name == "tvl1":
            specs.append((name, run_tvl1))
        elif name == "ldmvfi":
            specs.append((name, lambda f, d: run_ldmvfi(f, d, args.ldmvfi_config)))
        elif name == "rife":
            specs.append((name, lambda f, d: run_rife(f, d, args.rife_ckpt)))
        else:
            raise ValueError(f"Unknown model '{name}' (use tvl1/rife/ldmvfi, "
                             f"or --rife label=ckpt for extra RIFE models)")
    # Extra labeled RIFE checkpoints: --rife rife10=outputs/checkpoints/rife_10min/best.pt
    for item in (args.rife or []):
        if "=" not in item:
            raise ValueError(f"--rife expects label=path, got '{item}'")
        label, path = item.split("=", 1)
        specs.append((label, lambda f, d, p=path: run_rife(f, d, p)))
    return specs


# ─────────────────────────── evaluation ───────────────────────────
def evaluate_model(label, factory, files, device):
    predict = factory(files, device)
    rows = []
    for fp in files:
        s = load_processed(fp)
        f0, f1, gt = s["input_0"], s["input_1"], s["gt"]
        pred = predict(f0, f1)
        gt_np = gt.squeeze().numpy()
        m = compute_all_metrics(pred, gt_np)
        m["file"] = fp.name
        # Convective-activity proxy: minimum BT in the ground-truth patch (Kelvin).
        m["min_bt_k"] = float(denormalize_bt(gt_np).min())
        m["model"] = label
        rows.append(m)
    return rows


def summarize(rows):
    out = {}
    for k in METRIC_KEYS:
        vals = np.array([r[k] for r in rows], dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals):
            out[k] = {"mean": float(vals.mean()), "std": float(vals.std()),
                      "median": float(np.median(vals))}
    return out


# ─────────────────────────── reporting ───────────────────────────
def write_csv(all_rows, path):
    import csv
    cols = ["model", "file"] + METRIC_KEYS + ["min_bt_k"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in all_rows:
            w.writerow({c: r.get(c, "") for c in cols})


def plot_bars(summaries, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(summaries.keys())
    for metric in ["psnr", "ssim", "bt_rmse", "lpips"]:
        vals, errs, labels = [], [], []
        for m in models:
            if metric in summaries[m]:
                vals.append(summaries[m][metric]["mean"])
                errs.append(summaries[m][metric]["std"])
                labels.append(m)
        if not vals:
            continue
        colors = plt.cm.tab10(np.linspace(0, 1, len(labels)))
        plt.figure(figsize=(max(5, 1.3 * len(labels)), 4))
        plt.bar(labels, vals, yerr=errs, capsize=5, color=colors)
        plt.ylabel(metric)
        plt.title(f"{metric.upper()} by model (test set)")
        plt.tight_layout()
        plt.savefig(Path(fig_dir) / f"bar_{metric}.png", dpi=120)
        plt.close()


def plot_examples(files, device, specs, fig_dir, n=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not files:
        return
    # Pick the most convective cases (lowest min BT in gt) for an interesting grid.
    scored = []
    for fp in files:
        s = load_processed(fp)
        scored.append((denormalize_bt(s["gt"].numpy()).min(), fp))
    scored.sort(key=lambda x: x[0])
    chosen = [fp for _, fp in scored[:n]]

    predictors = [(label, factory(chosen, device)) for label, factory in specs]
    ncol = 3 + len(predictors)  # frame0, gt, frame1, + each model
    fig, axes = plt.subplots(n, ncol, figsize=(2.4 * ncol, 2.4 * n))
    axes = np.atleast_2d(axes)
    for i, fp in enumerate(chosen):
        s = load_processed(fp)
        f0, f1, gt = s["input_0"], s["input_1"], s["gt"]
        panels = [("frame0", f0.squeeze().numpy()),
                  ("gt", gt.squeeze().numpy()),
                  ("frame1", f1.squeeze().numpy())]
        for label, predict in predictors:
            panels.append((label, predict(f0, f1)))
        for j, (title, img) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            if i == 0:
                ax.set_title(title)
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(Path(fig_dir) / "example_grid.png", dpi=120)
    plt.close()


def main():
    ap = argparse.ArgumentParser(
        description="Cross-model evaluation on a given test set. "
                    "Point --processed_dir at any gap's dataset and --rife_ckpt / "
                    "--rife at the matching checkpoint(s).")
    ap.add_argument("--models", nargs="+", default=["tvl1", "rife", "ldmvfi"],
                    help="Standard models to run (tvl1/rife/ldmvfi).")
    ap.add_argument("--processed_dir", default="data/processed_10min",
                    help="Dataset whose test/ split is evaluated (e.g. data/processed_10min).")
    ap.add_argument("--rife_ckpt", default="outputs/checkpoints/rife_10min/best.pt",
                    help="Checkpoint used by the 'rife' model entry.")
    ap.add_argument("--rife", action="append", default=[], metavar="LABEL=CKPT",
                    help="Extra labeled RIFE model(s), repeatable. e.g. "
                         "--rife rife10=outputs/checkpoints/rife_10min/best.pt")
    ap.add_argument("--ldmvfi_config", default="configs/ldmvfi_config_10min.yaml")
    ap.add_argument("--metrics_dir", default="outputs/metrics")
    ap.add_argument("--fig_dir", default="outputs/figures")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    files = _load_test(args.processed_dir, args.limit)
    if not files:
        print(f"No test triplets in {args.processed_dir}/test. Run preprocess.py.")
        return

    Path(args.metrics_dir).mkdir(parents=True, exist_ok=True)
    Path(args.fig_dir).mkdir(parents=True, exist_ok=True)

    specs = build_specs(args)
    all_rows, summaries, available = [], {}, []
    for label, factory in specs:
        try:
            print(f"\nEvaluating {label} on {len(files)} test triplets "
                  f"({args.processed_dir})...")
            rows = evaluate_model(label, factory, files, device)
        except Exception as e:
            print(f"  Skipping {label}: {e}")
            continue
        all_rows.extend(rows)
        summaries[label] = summarize(rows)
        available.append((label, factory))
        print(f"  {label}: " + "  ".join(
            f"{k}={summaries[label][k]['mean']:.3f}"
            for k in ["psnr", "ssim", "bt_rmse"] if k in summaries[label]))

    if not all_rows:
        print("No models produced results.")
        return

    write_csv(all_rows, Path(args.metrics_dir) / "per_frame_metrics.csv")
    (Path(args.metrics_dir) / "summary.json").write_text(json.dumps(summaries, indent=2))
    plot_bars(summaries, args.fig_dir)
    plot_examples(files, device, available, args.fig_dir)

    print(f"\nWrote metrics -> {args.metrics_dir}")
    print(f"Wrote figures -> {args.fig_dir}")


if __name__ == "__main__":
    main()
