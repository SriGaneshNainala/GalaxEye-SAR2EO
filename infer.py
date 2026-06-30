"""
infer.py — SAR-to-EO inference, conforming to the I/O contract specified in
the GalaxEye assignment (Section 2.3):

  Input:  directory of single-channel Sentinel-1 SAR (VV) patches, 256x256,
          8-bit PNG, dB-scaled and min-max normalised to [0, 255].
  Output: directory of generated 256x256 RGB PNG images, same filenames as
          the corresponding inputs.
  CLI:    python infer.py --input_dir <path> --output_dir <path> --weights <path/to/checkpoint>
  Constraints: single GPU <=16GB VRAM, no internet access at inference time
               (weights loaded locally).

If the model was trained on additional SAR channels (e.g. VV+VH), this
script adapts the single-channel VV input by duplicating/zero-padding to
match the expected input channel count (see `adapt_input`).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent))
from models.pix2pix import UNetGenerator


def adapt_input(sar_tensor: torch.Tensor, expected_channels: int) -> torch.Tensor:
    """sar_tensor: (1, 1, H, W) single-channel VV input.
    If the model expects more channels (e.g. trained on VV+VH), duplicate
    the VV channel to fill the remaining channels. This is a documented
    fallback since only VV is guaranteed available at evaluation time."""
    c = sar_tensor.shape[1]
    if c == expected_channels:
        return sar_tensor
    if expected_channels > c:
        reps = [1] * sar_tensor.dim()
        reps[1] = expected_channels
        return sar_tensor.repeat(*reps)[:, :expected_channels]
    return sar_tensor[:, :expected_channels]


def load_model(weights_path: str, device: torch.device) -> UNetGenerator:
    ckpt = torch.load(weights_path, map_location=device)
    cfg = ckpt.get("config", {})
    model_cfg = cfg.get("model", {})
    in_channels = model_cfg.get("in_channels", 1)
    out_channels = model_cfg.get("out_channels", 3)
    base_filters = model_cfg.get("generator_base_filters", 64)

    G = UNetGenerator(in_channels=in_channels, out_channels=out_channels,
                       base_filters=base_filters).to(device)
    state_dict = ckpt["G"] if "G" in ckpt else ckpt
    G.load_state_dict(state_dict)
    G.eval()
    return G, in_channels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--weights", required=True, type=str)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"infer.py: using device {device}")

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    G, expected_channels = load_model(args.weights, device)

    input_files = sorted([p for p in input_dir.iterdir()
                           if p.suffix.lower() == ".png"])
    if len(input_files) == 0:
        print(f"No PNG files found in {input_dir}")
        return

    with torch.no_grad():
        for path in input_files:
            img = Image.open(path).convert("L")
            if img.size != (256, 256):
                img = img.resize((256, 256), Image.BILINEAR)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            arr = arr * 2.0 - 1.0  # -> [-1, 1], matches training normalisation
            sar_t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,H,W)
            sar_t = adapt_input(sar_t, expected_channels)

            fake_eo = G(sar_t)  # (1, 3, 256, 256), in [-1, 1]
            fake_eo = (fake_eo.clamp(-1, 1) + 1.0) / 2.0 * 255.0
            fake_eo = fake_eo.squeeze(0).permute(1, 2, 0).byte().cpu().numpy()

            out_img = Image.fromarray(fake_eo, mode="RGB")
            out_img.save(output_dir / path.name)

    print(f"Wrote {len(input_files)} generated EO images to {output_dir}")


if __name__ == "__main__":
    main()
