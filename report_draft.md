# SAR-to-EO Image Translation — Technical Report

GalaxEye Space — AI Research Intern Technical Assignment
**[Your Name]**

---

## 1. Abstract

**[FILL IN LAST, once results are final — 150-250 words. Should state: the
problem (SAR->EO translation is ill-posed), your approach (Pix2Pix cGAN,
U-Net + PatchGAN, L1 + adversarial + optional perceptual loss), dataset used,
headline LPIPS/FID/SSIM/PSNR numbers on val and test, your ablation finding,
and one sentence on generalisation to the held-out set.]**

---

## 2. Literature Survey

### 2.1 Image-to-image translation

Conditional adversarial networks were established as a general-purpose
solution to image-to-image translation by Isola et al. (Pix2Pix, 2017), who
showed that a U-Net generator paired with a "PatchGAN" discriminator —
which classifies overlapping image patches rather than the whole image —
produces sharper, more realistic outputs than pixel-wise losses alone, since
L1/L2 losses in isolation are known to average over plausible outputs and
produce blur. This is the starting point for the present work, since the
SEN1-2/SEN12MS datasets are pixel-aligned pairs, making the supervised
paired-translation setting directly applicable (as opposed to unpaired
methods).

For settings without paired data, Zhu et al. (CycleGAN, 2017) introduced a
cycle-consistency loss that enables translation between unpaired domains.
This is not required here since all three permitted datasets are
co-registered, but it remains a relevant alternative if paired supervision
were unavailable or if domain shift between training and the GalaxEye
held-out evaluation set proves severe.

More recent work has moved toward diffusion-based image translation
(e.g., SR3-style conditional diffusion, and palette-style image-to-image
diffusion models), which generally produce higher-fidelity, more diverse
outputs than GANs at the cost of substantially higher training and
inference compute and slower sampling — a relevant trade-off given the
assignment's free-tier GPU and <=16GB VRAM inference constraint.

### 2.2 SAR-to-optical translation specifically

SAR-to-optical translation is harder than generic image-to-image translation
because the input and output modalities are physically dissimilar: SAR
encodes radar backscatter (sensitive to surface roughness, dielectric
properties, and geometry) rather than reflected visible/near-infrared light,
so colour and fine spectral detail are not recoverable from SAR alone —
the mapping is fundamentally one-to-many. Prior work in this space
(building on Pix2Pix/CycleGAN backbones, and dedicated SAR2Opt-style
studies) consistently reports that GAN-based methods can reconstruct
plausible large-scale structure (built-up areas, water bodies, broad
vegetation patterns) but struggle with fine texture, rare land-cover types,
and colour fidelity in spectrally ambiguous regions — informing the error
analysis expected in Section 4 below.

A second consistent theme in this literature is the importance of speckle
noise handling: SAR amplitude images contain multiplicative speckle noise
that, if not addressed in preprocessing (e.g., via dB-scaling and
percentile-based normalisation, as used in this project), can dominate the
input signal and destabilise GAN training.

### 2.3 Gap addressed here

Most published SAR-to-EO work evaluates primarily on pixel-level metrics
(PSNR/SSIM), which the assignment explicitly argues are misleading for an
ill-posed problem since they reward conservative, blurry predictions. This
project instead ranks on perceptual metrics (LPIPS, FID) per the
assignment's evaluation criteria, and explicitly studies the pixel-vs-
perceptual metric gap as part of the analysis (Section 4.4) — a comparison
that is reported less consistently in the literature than the metrics
themselves.

**[Expand this section with 4-6 additional specific papers you actually
read — include proper citations/links. The above is a structural draft,
not a substitute for your own literature review.]**

---

## 3. Methodology

### 3.1 Dataset and preprocessing

**[FILL IN: which of the three permitted datasets you used, the exact
subset size and selection criteria, and why.]**

- SAR preprocessing: amplitude converted to dB scale
  (`10*log10(amplitude)`), clipped to the 1st/99th percentile per scene to
  suppress outlier speckle pixels, then min-max normalised to [0, 255]
  8-bit, matching the inference contract exactly (`data/dataset.py::sar_to_uint8`).
- Optical preprocessing: RGB channels normalised to [-1, 1] for Tanh-output
  compatibility with the generator.
- Train/val/test split: constructed at the **scene level**
  (`data/dataset.py::scene_split`, seed=42), not by random patch, since
  adjacent patches within a scene are near-duplicates and a patch-level
  split would leak information and inflate validation metrics. Split
  fractions: **[FILL IN actual val/test fractions and scene counts]**.

### 3.2 Architecture

- **Generator**: 8-level U-Net (`models/pix2pix.py::UNetGenerator`),
  1-channel SAR input -> 3-channel RGB output, skip connections between
  encoder/decoder at matching resolutions to preserve spatial structure
  (building footprints, coastlines, field boundaries) that L1 loss alone
  would otherwise blur. Base filter width is configurable for the capacity
  ablation (Section 3.4).
- **Discriminator**: 70x70 PatchGAN (`models/pix2pix.py::PatchGANDiscriminator`),
  conditioned on the input SAR patch (concatenated with the EO image),
  classifying local patches as real/fake rather than the whole image —
  this enforces local realism (texture, edges) while the L1 term enforces
  global structural correctness.

### 3.3 Loss function

Total generator loss: `L = lambda_l1 * L1(G(sar), eo) + lambda_gan * GAN(D(sar, G(sar))) [+ lambda_perceptual * VGG(G(sar), eo)]`

- L1 term anchors the output to plausible global structure/colour and
  stabilises early training.
- Adversarial term pushes the output distribution toward realistic texture
  statistics, counteracting the blur that L1-only training produces under
  an ill-posed mapping.
- Optional VGG perceptual term (ImageNet-pretrained VGG16 features) as a
  second realism signal, tested in the ablation below.

Loss weights: **[FILL IN final lambda values used]**, set in `configs/config.yaml`.

### 3.4 Controlled ablation

**[FILL IN: which ablation you actually ran. Recommended given time
budget: L1-only vs. L1+adversarial, since this is the most informative
single comparison for an ill-posed problem and directly supports the
pixel-vs-perceptual discussion the assignment asks for. Alternative:
generator capacity (`generator_base_filters`: 32 vs 64), if compute-limited.]**

Setup: identical data split, identical training budget (epochs, batch size,
optimizer, seed) between the two runs; only the toggled loss term/capacity
differs. Results reported in Section 4.3.

### 3.5 Training details

Optimizer Adam (beta1=0.5, beta2=0.999), learning rate **[FILL IN]**,
batch size **[FILL IN]**, **[FILL IN]** epochs, mixed precision (AMP)
enabled to fit free-tier GPU memory/time budgets. Full config in
`configs/config.yaml`.

### 3.6 Approaches considered but not pursued

**[FILL IN if applicable — e.g. "Conditional diffusion was considered but
not pursued given the inference-time <=16GB VRAM / no-internet constraint
and the multi-day training budget required for competitive FID, which was
incompatible with the assignment's time window. CycleGAN was not used since
SEN1-2 is fully paired and co-registered, so the paired Pix2Pix setting is
strictly more informative here."]**

---

## 4. Results

### 4.1 Quantitative metrics

| Split      | LPIPS ↓ | FID ↓ | SSIM ↑ | PSNR ↑ |
|------------|---------|-------|--------|--------|
| Validation | **[ ]** | **[ ]** | **[ ]** | **[ ]** |
| Test       | **[ ]** | **[ ]** | **[ ]** | **[ ]** |

### 4.2 Loss curves

**[Insert `outputs/loss_curve.png` here.]** Discuss convergence behaviour,
any train/val divergence (overfitting signal), and how it informed the
checkpoint/epoch you selected for final evaluation. For the adversarial run,
note generator/discriminator loss balance (neither should collapse to
near-zero, which would indicate the other network has stopped learning).

### 4.3 Ablation results

| Configuration         | LPIPS ↓ | FID ↓ | SSIM ↑ | PSNR ↑ |
|------------------------|---------|-------|--------|--------|
| **[Config A, e.g. L1 only]** | **[ ]** | **[ ]** | **[ ]** | **[ ]** |
| **[Config B, e.g. L1+adv]**  | **[ ]** | **[ ]** | **[ ]** | **[ ]** |

**[FILL IN: discuss the direction and magnitude of the effect. Expected
pattern, to verify against your actual numbers: L1-only should win on
PSNR/SSIM (rewards conservative/blurry predictions) but lose on LPIPS/FID
(perceptually worse) relative to L1+adversarial — this is the core
pixel-vs-perceptual tension the assignment asks you to engage with.]**

### 4.4 Qualitative results and error analysis

**[Insert `outputs/qualitative_grid.png` — at least 5 SAR -> generated ->
ground-truth triplets, covering both successes and failures.]**

**[FILL IN discussion: where does the model fail and why? Expected
candidates to check against your actual outputs: (a) water bodies — SAR
backscatter from calm water is very low/uniform, so colour is
under-determined and the model may default to a generic dark-blue/green
prior; (b) dense urban/high-texture areas — strong, complex backscatter
from corner reflectors (buildings) can be mismapped to incorrect colours
since texture-color correlation is weak; (c) rare land-cover classes
under-represented in the training subset, where the model falls back to
the dominant training-distribution colour statistics (a "mode collapse
toward the mean" failure mode consistent with the ill-posedness of the
task).]**

### 4.5 Pixel-vs-perceptual gap

**[FILL IN: explicitly compare what PSNR/SSIM vs LPIPS/FID say about the
same outputs, using your own numbers and 1-2 example images where the gap
is visible — e.g. an output that scores reasonably on PSNR but looks
visibly blurry/wrong, or vice versa.]**

---

## 5. Future Work

Assuming a first month at GalaxEye building on this baseline:

1. **Multi-channel SAR input.** Re-train using SEN12MS's VV+VH pairs (the
   current submission uses VV-only to match the inference contract, but
   the model architecture already supports more input channels via
   `adapt_input` in `infer.py`) — cross-polarisation typically carries
   complementary structural information, especially for vegetation and
   urban discrimination, and could meaningfully improve fine-texture
   accuracy.
2. **Conditional diffusion model.** Given more compute/time budget, a
   latent-diffusion or palette-style conditional diffusion model is the
   most promising direction for closing the FID/LPIPS gap further, since
   diffusion models handle multi-modal output distributions (the
   one-to-many SAR->EO mapping) more naturally than a single-sample GAN
   generator.
3. **Geographic/seasonal stratified evaluation.** Break down metrics by
   biome/land-cover type and season (using SEN12MS's MODIS land-cover
   labels) rather than a single aggregate number, to directly identify
   which scene types drive the held-out generalisation gap.
4. **Uncertainty-aware outputs.** Since the task is fundamentally
   under-determined, predicting a distribution (e.g. via an ensemble, or a
   diffusion model's natural sample diversity) rather than a single point
   estimate would better communicate model confidence to downstream users.
5. **Domain adaptation for held-out geographies.** Since the GalaxEye
   private evaluation set covers unseen geographies, techniques like
   test-time normalisation statistics adaptation or training on a more
   geographically diverse subset (rather than maximising patch count from
   few regions) likely matter more for generalisation than further
   architecture tuning.

**[Adjust/expand based on what your actual failure analysis reveals.]**

---

## 6. Conclusion

**[FILL IN: 2-3 paragraphs. Key takeaways from your numbers/ablation;
an honest statement of current limitations — e.g. limited training subset
size relative to full dataset, single-architecture exploration given time
constraints, VV-only input, free-tier GPU epoch budget — and what that
implies for how much weight to put on the reported metrics.]**

---

## 7. Time and Resource Log

| Activity            | Time spent |
|----------------------|------------|
| Data exploration      | **[ ]** |
| Literature reading     | **[ ]** |
| Implementation         | **[ ]** |
| Training               | **[ ]** |
| Evaluation              | **[ ]** |
| Report writing          | **[ ]** |
| **Total**               | **[ ]** |

- **Machine**: **[FILL IN: Colab/Kaggle, tier, GPU model, VRAM, # GPUs]**
- **Training time**: **[FILL IN: time/epoch, total wall-clock]**
- **Constraints encountered**: **[FILL IN: e.g. free-tier session time
  limits capping epochs/dataset subset size, and how that shaped your
  dataset-subset and architecture choices.]**
