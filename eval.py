"""
eval.py — compute LPIPS, FID, SSIM, PSNR between generated and ground-truth
EO images.

Usage:
    python eval.py --pred_dir outputs/preds/val --gt_dir data/val/s2 --out outputs/metrics_val.json

Requires: lpips, pytorch-fid (or torchmetrics[image]), scikit-image
    pip install lpips pytorch-fid scikit-image
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn
from skimage.metrics import peak_signal_noise_ratio as psnr_fn

import lpips
from pytorch_fid.fid_score import calculate_fid_given_paths


def load_image(path, size=256):
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", required=True)
    parser.add_argument("--gt_dir", required=True)
    parser.add_argument("--out", default="outputs/metrics.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    pred_dir, gt_dir = Path(args.pred_dir), Path(args.gt_dir)
    pred_files = sorted(pred_dir.glob("*.png"))
    if len(pred_files) == 0:
        raise RuntimeError(f"No predictions found in {pred_dir}")

    lpips_model = lpips.LPIPS(net="alex").to(args.device)

    ssim_scores, psnr_scores, lpips_scores = [], [], []

    for pred_path in pred_files:
        gt_path = gt_dir / pred_path.name.replace("s1_", "s2_")
        if not gt_path.exists():
            gt_path = gt_dir / pred_path.name
        if not gt_path.exists():
            print(f"Warning: no GT match for {pred_path.name}, skipping")
            continue

        pred_arr = load_image(pred_path)
        gt_arr = load_image(gt_path)

        ssim_scores.append(ssim_fn(gt_arr, pred_arr, channel_axis=2, data_range=255))
        psnr_scores.append(psnr_fn(gt_arr, pred_arr, data_range=255))

        pred_t = torch.from_numpy(pred_arr).permute(2, 0, 1).float().unsqueeze(0) / 127.5 - 1.0
        gt_t = torch.from_numpy(gt_arr).permute(2, 0, 1).float().unsqueeze(0) / 127.5 - 1.0
        with torch.no_grad():
            d = lpips_model(pred_t.to(args.device), gt_t.to(args.device))
        lpips_scores.append(d.item())

    fid_value = calculate_fid_given_paths(
        [str(pred_dir), str(gt_dir)], batch_size=50, device=args.device, dims=2048
    )

    results = {
        "n_images": len(ssim_scores),
        "LPIPS": float(np.mean(lpips_scores)),
        "FID": float(fid_value),
        "SSIM": float(np.mean(ssim_scores)),
        "PSNR": float(np.mean(psnr_scores)),
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
