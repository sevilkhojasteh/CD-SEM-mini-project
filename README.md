# CD-SEM Mini-Project: Class-Conditioned Synthetic SEM Image Generation

A small end-to-end version of an AI pipeline that generates realistic CD-SEM (Critical Dimension Scanning Electron Microscope) images from chip layouts. It covers pattern classification, class-conditioned image generation, and metrology-based evaluation, including a test on a pattern family never seen in training.

> **Note:** all data here is **simulated**. The "real" SEM images are produced by a simple physics-inspired simulator, not by a microscope. The goal is to understand and prototype the pipeline, not to reach production accuracy.

---

## Motivation

In semiconductor manufacturing, chip patterns (lines, contact holes, line ends) are printed on silicon wafers at the nanometre scale. A **CD-SEM** images them to measure their **critical dimensions** (for example, the width of a line). Real SEM images are slow and expensive to acquire, so a model that generates realistic SEM images directly from the **layout** (the design "blueprint") can:

- provide training data for other tools (contour extraction, defect detection);
- test measurement algorithms against a known ground truth;
- reduce the number of real microscope acquisitions.

Because chips contain many pattern families, a **universal** generator benefits from knowing which family it is drawing. So the pipeline first **classifies** the pattern, then **conditions** the generator on that class.

---

## Pipeline

```
Layout clip ──► Classifier (geometric rules or CNN) ──► class
     │                                                    │
     └──────────────► Conditional generator ◄─────────────┘
                     (layout + class → SEM image)
                               │
                               ▼
              Evaluation: SSIM, PSNR, CD error (per class)
```

### 1. Synthetic layouts
Three pattern families, 64×64 binary clips with random pitch and width:
- **lines**: dense lines and spaces (1D);
- **holes**: arrays of contact holes (2D);
- **line_ends**: lines interrupted by a gap (tip-to-tip).

### 2. Simulated SEM images
Each layout is turned into a "SEM-like" image with:
- **corner rounding**: Gaussian blur, imitating lithography;
- **line-edge roughness**: random edge displacement;
- **bright edges**: Sobel edge enhancement, imitating the SEM edge effect, where more secondary electrons escape at edges;
- **shot noise**: Poisson noise, since few electrons are counted per pixel at low dose.

### 3. Pattern classification (two approaches)
- **Geometric:** hand-crafted features (pattern density, row/column variance, edge counts) + a Random Forest. Fast and interpretable.
- **AI:** a small CNN (2 convolutional layers + a linear layer) trained on the layout clips.

### 4. Class-conditioned generator
A small **U-Net** with a skip connection. The pattern class enters as a **learned embedding** added to the bottleneck features (a FiLM-like conditioning). It is trained with an **L1 loss** between generated and target images, which is the reconstruction term of pix2pix, without its adversarial discriminator.

### 5. Evaluation (per pattern family)
- **SSIM** and **PSNR**: pixel-level similarity to the target image.
- **CD error (pixels)**: the critical dimension is measured the same way on the generated and target images, and the absolute difference is reported. This is the metric that matters in metrology: *would you measure the same thing on the synthetic image as on the real one?*

---

## Files

| File | Description |
|---|---|
| `cdsem_mini.py` | Full pipeline; the generator is trained on all 3 families |
| `cdsem_mini_holdout.py` | Same pipeline, but **line_ends are held out** of generator training to test generalisation to an unseen family |
| `results.png` | Layout / target / generated images for each family (all families in training) |
| `results_holdout.png` | Same, for the hold-out experiment |

---

## How to run

```bash
pip install torch numpy scipy scikit-image scikit-learn matplotlib
python cdsem_mini.py            # baseline: all families in training
python cdsem_mini_holdout.py    # hold-out: line_ends unseen by the generator
```

Runs on a laptop CPU in a few minutes. Training: 900 clips (300 per family); test: 180 clips (60 per family).

---

## Results

### Classification

| Method | Test accuracy |
|---|---|
| Geometric features + Random Forest | 100% |
| Small CNN | 100% |

Both reach 100% because the three synthetic families are very distinct. On real layouts with complex 2D patterns, hand-crafted geometric rules would be expected to struggle first.

### Generation, experiment 1: all families in training (`cdsem_mini.py`)

| Family | SSIM | PSNR | CD error |
|---|---|---|---|
| lines | 0.773 | 18.4 dB | 0.63 px |
| holes | 0.679 | 19.1 dB | 0.72 px |
| line_ends | 0.723 | 18.5 dB | 0.30 px |

![Baseline results](results.png)

### Generation, experiment 2: line_ends held out (`cdsem_mini_holdout.py`)

The generator is trained on lines and holes only (600 clips). At test time, line_ends receive the closest known class ("lines").

| Family | SSIM | PSNR | CD error |
|---|---|---|---|
| lines | 0.774 | 18.3 dB | 0.95 px |
| holes | 0.678 | 19.0 dB | 1.34 px |
| line_ends (**unseen**) | 0.725 | 18.0 dB | 0.66 px |

![Hold-out results](results_holdout.png)

---

## Findings

1. **Geometry is learned well.** The generator places patterns and bright edges correctly, with a CD error around or below one pixel.
2. **Images are too smooth.** With only an L1 loss, the generator produces the *average* image: shot noise and line-edge roughness are missing. The training loss plateaus around 0.09 from epoch 2, because random noise cannot be predicted pixel by pixel. This is why pix2pix adds an adversarial (PatchGAN) loss, and why diffusion models are used for realistic textures.
3. **Pixel metrics have limits.** SSIM and PSNR stay moderate even when the geometry is right, because the target is noisy and the output is smooth. Metrology metrics such as CD error are more meaningful for this application.
4. **Generalisation to an unseen family.** The CD error of held-out line ends doubled (0.30 → 0.66 px). However, the seen families also degraded (less training data, single random seed), so this run alone cannot separate the effect of an unseen family from the effect of less data. Line ends are also geometrically close to lines, which makes them an easy unseen family.

---

## Limitations

- Fully simulated data; real SEM images include charging, contrast drift and more complex noise.
- Only 3 simple pattern families; real layouts contain complex 2D shapes.
- Single random seed per experiment; no confidence intervals.
- Small model and small images (64×64).

## Next steps

- Add a **PatchGAN discriminator** (full pix2pix) or a **conditional diffusion model** to reproduce realistic noise and roughness.
- Run **several seeds** and report mean ± standard deviation.
- Add an **equal-data baseline** to isolate the effect of an unseen family.
- Hold out a **more different family** (for example, holes) to test generalisation more strictly.
- Add **noise-texture metrics** (noise histogram, power spectrum, LER statistics) and **FID**.

---

## References

- Isola et al., *Image-to-Image Translation with Conditional Adversarial Networks* (pix2pix), CVPR 2017.
- Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
- Perez et al., *FiLM: Visual Reasoning with a General Conditioning Layer*, AAAI 2018.
- Ho et al., *Denoising Diffusion Probabilistic Models*, NeurIPS 2020.

---

*Author: Sevil Khojasteh Nejat, M2 Multimedia Networking, Université Paris-Saclay*
