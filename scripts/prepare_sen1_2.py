"""
prepare_sen1_2.py — reorganises a raw SEN1-2 download into the scene-grouped
layout expected by data/dataset.py:

    out_root/s1/<ROI_scene>/s1_<scene>_<patch>.png
    out_root/s2/<ROI_scene>/s2_<scene>_<patch>.png

The raw SEN1-2 archive ships SAR and optical patches in parallel
ROIxxxx_<season> folders already; this script optionally subsets by season /
ROI count so you don't need to download or process the full ~44GB.

Usage:
    python scripts/prepare_sen1_2.py --raw_root /path/to/sen1-2_raw \
        --out_root /content/sen1-2_subset --max_scenes 40

SAR patches are converted to dB-scaled, min-max normalised 8-bit PNG at this
stage, matching the inference contract.
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def convert_sar_patch(src_path: Path, dst_path: Path):
    """SEN1-2 ships SAR patches already as 8-bit grayscale PNGs derived
    from dB-scaled amplitude. If your raw source is float/GeoTIFF instead,
    swap this for a rasterio read + sar_to_uint8() from data/dataset.py."""
    img = Image.open(src_path).convert("L")
    img.save(dst_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_root", required=True, help="Path to extracted SEN1-2 download")
    parser.add_argument("--out_root", required=True)
    parser.add_argument("--max_scenes", type=int, default=None,
                         help="Cap number of ROI scenes copied (for a manageable subset)")
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    (out_root / "s1").mkdir(parents=True, exist_ok=True)
    (out_root / "s2").mkdir(parents=True, exist_ok=True)

    s1_scene_dirs = sorted([d for d in raw_root.glob("s1_*") if d.is_dir()])
    if args.max_scenes:
        s1_scene_dirs = s1_scene_dirs[: args.max_scenes]

    for s1_dir in s1_scene_dirs:
        scene_id = s1_dir.name.replace("s1_", "")
        s2_dir = raw_root / f"s2_{scene_id}"
        if not s2_dir.exists():
            print(f"Skipping {scene_id}: no matching s2 folder")
            continue

        out_s1 = out_root / "s1" / scene_id
        out_s2 = out_root / "s2" / scene_id
        out_s1.mkdir(parents=True, exist_ok=True)
        out_s2.mkdir(parents=True, exist_ok=True)

        for s1_patch in s1_dir.glob("*.png"):
            convert_sar_patch(s1_patch, out_s1 / f"s1_{scene_id}_{s1_patch.name}")
        for s2_patch in s2_dir.glob("*.png"):
            shutil.copy(s2_patch, out_s2 / f"s2_{scene_id}_{s2_patch.name}")

        print(f"Copied scene {scene_id}")

    print(f"Done. Prepared dataset at {out_root}")


if __name__ == "__main__":
    main()
