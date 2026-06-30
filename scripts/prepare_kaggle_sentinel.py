"""
prepare_kaggle_sentinel.py — organizes the Kaggle "Sentinel1&2 Image Pairs
(segregated by terrain)" dataset into the scene-grouped layout expected by
data/dataset.py.

Source layout (as downloaded/extracted):
    raw_root/v_2/<terrain>/s1/ROIs<collection>_<season>_s1_<sceneNum>_p<patchNum>.png
    raw_root/v_2/<terrain>/s2/ROIs<collection>_<season>_s2_<sceneNum>_p<patchNum>.png

This script:
  - parses each filename to recover (collection, season, sceneNum, patchNum)
  - groups patches into a scene id = "<terrain>_<collection>_<season>_<sceneNum>"
    so the train/val/test split in data/dataset.py is scene-level, not
    random-patch-level (avoiding leakage between near-duplicate adjacent
    patches)
  - copies (or converts, for SAR) matched s1/s2 pairs into:
        out_root/s1/<scene_id>/s1_<scene_id>_p<patchNum>.png
        out_root/s2/<scene_id>/s2_<scene_id>_p<patchNum>.png
  - optionally caps the number of scenes / patches per scene, since a CPU
    laptop run should use a small subset, not the full archive

Usage:
    python scripts/prepare_kaggle_sentinel.py ^
        --raw_root "C:\\Users\\GANESH\\sar2eo\\raw_data\\v_2" ^
        --out_root "C:\\Users\\GANESH\\sar2eo\\data\\sen1-2_subset" ^
        --terrains urban ^
        --max_scenes 15 ^
        --max_patches_per_scene 40
"""

import argparse
import re
import shutil
from pathlib import Path
from collections import defaultdict

FNAME_RE = re.compile(r"^(ROIs\d+)_([a-zA-Z]+)_(s[12])_(\d+)_p(\d+)\.png$")


def parse_filename(fname: str):
    m = FNAME_RE.match(fname)
    if not m:
        return None
    collection, season, modality, scene_num, patch_num = m.groups()
    return collection, season, modality, scene_num, patch_num


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_root", required=True,
                         help=r'Path to the extracted "v_2" folder')
    parser.add_argument("--out_root", required=True)
    parser.add_argument("--terrains", nargs="+", default=None,
                         help="Subset of terrain folders to use (default: all found)")
    parser.add_argument("--max_scenes", type=int, default=20,
                         help="Cap total number of scenes copied, across all terrains")
    parser.add_argument("--max_patches_per_scene", type=int, default=40,
                         help="Cap patches copied per scene (keeps subset small for CPU training)")
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    (out_root / "s1").mkdir(parents=True, exist_ok=True)
    (out_root / "s2").mkdir(parents=True, exist_ok=True)

    terrain_dirs = sorted([d for d in raw_root.iterdir() if d.is_dir()])
    if args.terrains:
        terrain_dirs = [d for d in terrain_dirs if d.name in args.terrains]

    if not terrain_dirs:
        print(f"No terrain folders found under {raw_root}. "
              f"Found: {[d.name for d in raw_root.iterdir() if d.is_dir()]}")
        return

    scenes_done = 0

    for terrain_dir in terrain_dirs:
        if scenes_done >= args.max_scenes:
            break
        s1_dir = terrain_dir / "s1"
        s2_dir = terrain_dir / "s2"
        if not s1_dir.exists() or not s2_dir.exists():
            print(f"Skipping {terrain_dir.name}: missing s1/ or s2/ subfolder")
            continue

        # Group s1 filenames by scene id
        scene_to_patches = defaultdict(list)  # scene_id -> list of (s1_path, patch_num)
        for s1_path in s1_dir.glob("*.png"):
            parsed = parse_filename(s1_path.name)
            if parsed is None:
                continue
            collection, season, modality, scene_num, patch_num = parsed
            scene_id = f"{terrain_dir.name}_{collection}_{season}_{scene_num}"
            scene_to_patches[scene_id].append((s1_path, patch_num))

        for scene_id, patches in sorted(scene_to_patches.items()):
            if scenes_done >= args.max_scenes:
                break

            out_s1 = out_root / "s1" / scene_id
            out_s2 = out_root / "s2" / scene_id
            copied = 0

            for s1_path, patch_num in patches:
                if copied >= args.max_patches_per_scene:
                    break
                s2_name = s1_path.name.replace("_s1_", "_s2_")
                s2_path = s2_dir / s2_name
                if not s2_path.exists():
                    continue

                out_s1.mkdir(parents=True, exist_ok=True)
                out_s2.mkdir(parents=True, exist_ok=True)

                dst_s1_name = f"s1_{scene_id}_p{patch_num}.png"
                dst_s2_name = f"s2_{scene_id}_p{patch_num}.png"
                shutil.copy(s1_path, out_s1 / dst_s1_name)
                shutil.copy(s2_path, out_s2 / dst_s2_name)
                copied += 1

            if copied > 0:
                print(f"Scene {scene_id}: copied {copied} pairs")
                scenes_done += 1

    print(f"\nDone. Prepared {scenes_done} scenes at {out_root}")
    print("Next: update configs/config.yaml -> data.root to point at this folder "
          "(use forward slashes or a raw string, e.g. \"C:/Users/GANESH/sar2eo/data/sen1-2_subset\").")


if __name__ == "__main__":
    main()
