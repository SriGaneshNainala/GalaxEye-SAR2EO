"""
make_qualitative_figure.py — builds a side-by-side grid of
SAR input | generated EO | ground-truth EO triplets for the report.

Usage:
    python scripts/make_qualitative_figure.py \
        --sar_dir data/test/s1 --pred_dir outputs/preds/test --gt_dir data/test/s2 \
        --filenames s1_ROI001_p0003.png s1_ROI045_p0012.png ... \
        --out outputs/qualitative_grid.png

Pick filenames manually after reviewing outputs/preds — include both good
and bad (failure case) examples per assignment Section 4.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sar_dir", required=True)
    parser.add_argument("--pred_dir", required=True)
    parser.add_argument("--gt_dir", required=True)
    parser.add_argument("--filenames", nargs="+", required=True,
                         help="SAR filenames (s1_*) to include, >=5 recommended")
    parser.add_argument("--out", default="outputs/qualitative_grid.png")
    args = parser.parse_args()

    sar_dir, pred_dir, gt_dir = Path(args.sar_dir), Path(args.pred_dir), Path(args.gt_dir)
    n = len(args.filenames)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    if n == 1:
        axes = [axes]

    col_titles = ["SAR input", "Generated EO", "Ground truth EO"]
    for row, fname in enumerate(args.filenames):
        sar_img = Image.open(sar_dir / fname).convert("L")
        pred_img = Image.open(pred_dir / fname).convert("RGB")
        gt_name = fname.replace("s1_", "s2_")
        gt_path = gt_dir / gt_name if (gt_dir / gt_name).exists() else gt_dir / fname
        gt_img = Image.open(gt_path).convert("RGB")

        for col, img in enumerate([sar_img, pred_img, gt_img]):
            ax = axes[row][col]
            cmap = "gray" if col == 0 else None
            ax.imshow(img, cmap=cmap)
            ax.axis("off")
            if row == 0:
                ax.set_title(col_titles[col])

    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Saved qualitative grid to {args.out}")


if __name__ == "__main__":
    main()
