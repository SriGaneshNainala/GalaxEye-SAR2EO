# SAR-to-EO Image Translation

GalaxEye Satellite AI Research Intern — Technical Assignment

## Project Description

This repository implements a conditional GAN (Pix2Pix-style: U-Net generator +
PatchGAN discriminator) that translates single-channel Sentinel-1 SAR (VV)
256x256 patches into 256x256 RGB Sentinel-2-like optical imagery. SAR-to-EO
is an ill-posed, one-to-many mapping problem (SAR carries no spectral
information), so the model is trained with a combination of L1
reconstruction loss and an adversarial loss to favour perceptually realistic
outputs over blurry, mean-seeking ones; an optional VGG perceptual loss term
is included as a controlled ablation. See the accompanying technical report
for full methodology, literature review, and analysis.

## Requirements

- Python 3.10+
- CUDA-capable GPU (tested on free-tier Colab/Kaggle, <=16GB VRAM)
- See `requirements.txt` for pinned dependencies.

## Environment Setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

On Colab/Kaggle, the GPU and most dependencies are pre-installed; just run:

```bash
!pip install -r requirements.txt
```

## Dataset Structure

This project uses **[FILL IN: e.g. SEN1-2 (CC-BY 4.0), subset of N scenes]**
from the permitted datasets (Section 2.1 of the assignment). Cite the
dataset(s) you actually used here, with attribution per their license.

Expected directory layout after running `scripts/prepare_sen1_2.py` (or the
SEN12MS equivalent — extract RGB from bands B4/B3/B2 first):

```
data_root/
  s1/
    ROI1234/
      s1_ROI1234_p0001.png   # 8-bit, dB-scaled, min-max normalised SAR (VV)
      ...
  s2/
    ROI1234/
      s2_ROI1234_p0001.png   # RGB optical, same patch grid
      ...
```

Scenes are split at the **scene level** (not random patch level) into
train/val/test to avoid leakage from adjacent near-duplicate patches — see
`data/dataset.py::scene_split` and `configs/config.yaml` for the exact
fractions and seed. The resulting split is persisted to
`outputs/scene_split.yaml` for reproducibility.

To prepare a subset of SEN1-2:

```bash
python scripts/prepare_sen1_2.py --raw_root /path/to/raw_sen1-2 \
    --out_root data/sen1-2_subset --max_scenes 40
```

## Training

```bash
python train.py --config configs/config.yaml
```

All hyperparameters (learning rate, batch size, epochs, optimizer, loss
weights, image size, augmentations, seed, ablation toggles) are defined in
`configs/config.yaml`. Training logs per-epoch train/validation loss (and
generator/discriminator losses for the adversarial run) to
`outputs/loss_log.csv` and `outputs/loss_curve.png`, and checkpoints to
`outputs/checkpoints/`.

To reproduce the controlled ablation (L1-only vs. L1+adversarial, or
with/without perceptual loss), toggle `loss.use_adversarial` /
`loss.use_perceptual` in the config and re-run with a distinct `log_dir`.

## Inference

Conforms to the assignment's I/O contract: single-channel 8-bit, dB-scaled,
min-max-normalised SAR (VV) PNGs in -> RGB PNGs out, same filenames.

```bash
python infer.py --input_dir <path/to/sar_pngs> \
                 --output_dir <path/to/output_eo_pngs> \
                 --weights outputs/checkpoints/generator_latest.pt
```

Runs on a single GPU with <=16GB VRAM, no internet access required (weights
loaded locally from the `--weights` path).

## Evaluation

```bash
python eval.py --pred_dir outputs/preds/test --gt_dir data/sen1-2_subset/s2/test \
                --out outputs/metrics_test.json
```

Computes LPIPS, FID, SSIM, and PSNR between generated and ground-truth EO
images. Run separately on the validation and test splits.

## Model Weights

**[FILL IN: public download link — Google Drive / Hugging Face Hub / OneDrive,
no request-access gate — after training completes]**

## Results

**[FILL IN after training. Template:]**

| Split      | LPIPS ↓ | FID ↓ | SSIM ↑ | PSNR ↑ |
|------------|---------|-------|--------|--------|
| Validation |         |       |        |        |
| Test       |         |       |        |        |

**Ablation: [e.g. L1 only vs. L1 + adversarial]**

| Configuration       | LPIPS ↓ | FID ↓ | SSIM ↑ | PSNR ↑ |
|---------------------|---------|-------|--------|--------|
| L1 only             |         |       |        |        |
| L1 + adversarial     |         |       |        |        |

Training/validation loss curve: `outputs/loss_curve.png`

Qualitative SAR -> generated -> ground-truth triplets: `outputs/qualitative_grid.png`
(generated via `scripts/make_qualitative_figure.py`)

## Citation / References

- Isola et al., "Image-to-Image Translation with Conditional Adversarial
  Networks" (Pix2Pix), CVPR 2017.
- Schmitt et al., SEN1-2 dataset, CC-BY 4.0, https://mediatum.ub.tum.de/1436631
- Schmitt et al., SEN12MS dataset, CC-BY, https://mediatum.ub.tum.de/1474000
- **[FILL IN: any additional papers/codebases consulted, and the exact
  dataset(s)/subset used]**
