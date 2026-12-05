<div align="center">

# PixAR-Lite

### Fast and Sharp Image Generation by Compressing First

*A miniature "compress first, then write codes" image generator, built from scratch and benchmarked against pixel-by-pixel and VAE baselines on Fashion-MNIST.*

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-from%20scratch-EE4C2C?logo=pytorch&logoColor=white)
![Colab](https://img.shields.io/badge/Runs%20on-free%20Colab%20T4-F9AB00?logo=googlecolab&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-Fashion--MNIST-black)
![Status](https://img.shields.io/badge/Status-complete%20(single--seed%20study)-green)

</div>

---

## Table of Contents

1. [Overview](#1-overview)
2. [The Gap We Worked On](#2-the-gap-we-worked-on)
3. [Our Idea](#3-our-idea)
4. [Pipeline](#4-pipeline)
5. [Research Questions](#5-research-questions)
6. [Key Results](#6-key-results)
7. [Figures](#7-figures)
8. [Getting Started](#9-getting-started)
9. [Evaluation Protocol](#10-evaluation-protocol)
10. [Limitations](#11-limitations)
11. [Future Work](#12-future-work)
12. [Citation](#13-citation)
13. [References](#14-references)
---

## 1. Overview

Image generators tend to be either **sharp but slow** (pixel-by-pixel autoregressive models) or **fast but blurry** (VAEs). **PixAR-Lite** is a small, fully tested implementation of the recipe used by modern systems: **compress the image into a short grid of discrete codes, then generate the codes instead of the pixels.**

On a free Google Colab T4 GPU we trained and compared four kinds of generators on **Fashion-MNIST** (60,000 grayscale 28×28 clothing images):

| Stage | Model | Purpose |
| :---: | --- | --- |
| **A** | Gated PixelCNN | Sharp baseline with an **exact** likelihood |
| **B** | VAE with a PixelCNN decoder | Study of **posterior collapse** |
| **C** | VQ-VAE + code writer (masked-convolution or causal Transformer) | The **compress-first** hybrid |
| **D** | Evaluation toolkit and analysis | Exposure bias, speed vs. quality, inpainting |

The headline question: **does writing short code sequences instead of raw pixels make a model's mistakes pile up less (exposure bias)?**

---

## 2. The Gap We Worked On

There are two classic ways to build an image generator, and each has a weakness.

| Approach | Strength | Weakness |
| --- | --- | --- |
| **Pixel by pixel (PixelCNN)** | Sharp images, exact likelihood score | **Slow.** A 28×28 image needs 784 steps in a row; a megapixel image would need a million. |
| **Compress and decode (VAE)** | **Fast.** One pass is enough. | **Blurry.** The decoder averages when it is unsure. |

There is also a quieter third problem, called **exposure bias**. During training, an autoregressive model always sees the *true* previous pixels (teacher forcing). During generation it sees its *own earlier guesses*, mistakes included, and small mistakes can pile up along a long sequence.

> **The gap: generating images is either slow or blurry, and long sequences make mistakes accumulate.**
> PixAR-Lite measures whether compressing first closes that gap, and what it costs.

---

## 3. Our Idea

**Compress first, then write the codes.**

1. A **VQ-VAE** shrinks every 28×28 image into a small grid of whole numbers (for example 7×7), where each number points to one entry in a shared *codebook* of image patterns.
2. A second model, the **code writer**, learns to write those numbers one after another.
3. A **decoder** paints the final image from the codes.

At 7×7 this cuts the sequential steps from **784 to 49**, while the code writer keeps the exact-likelihood behavior of an autoregressive model. New images need **no real image at all**.

The short animation below shows the whole idea: compress a real image into codes, let the code writer invent a new code grid one code at a time, and decode it into a new image. *(The bars are illustrative; the measured speed-up is about 140×.)*

<div align="center">

<img src="assets/pipeline-animation.svg" alt="Animated plain-language walkthrough of the full PixAR-Lite pipeline: data, Stages A, B, C and D." width="860">

</div>

---

## 4. Pipeline

The project is five notebooks that pass results to each other through Google Drive. Run them in this order: **A → D1 → B → C → D2**.

<div align="center">

<img src="assets/pipeline-doodle.svg" alt="PixAR-Lite in one picture: the closet of Fashion-MNIST photos, the slow pixel painter (Stage A), the squash-and-redraw VAE (Stage B), the 7x7 code grid with a fast code writer (Stage C), and the judges (Stage D)." width="900">

</div>

<div align="center">

<img src="assets/pixar_lite_pipeline_drawio.svg" alt="PixAR-Lite pipeline: Fashion-MNIST feeds Stage A (Gated PixelCNN, 784 steps), Stage B (VAE with PixelCNN decoder) and Stage C (VQ-VAE, 7x7 code grid, code writer, decoder); all three are scored by the Stage D evaluation." width="900">

</div>

| Order | Notebook | What it does | Output passed on |
| :-: | --- | --- | --- |
| 1 | **Stage A** | Trains the pixel-level Gated PixelCNN. It writes 784 pixels one by one: sharp, but slow (0.77 s per image). | Checkpoint, test bpd (2.772 unconditional) |
| 2 | **Stage D1** | Builds the shared evaluation tools (classifier-feature FID, hand-off test, inpainting) and runs the pixel-model tests. | Classifier, FID reference, pixel baseline |
| 3 | **Stage B** | Trains the VAE with a PixelCNN decoder and tests for posterior collapse (RQ3). | Checkpoints, KL and bound curves |
| 4 | **Stage C** | Trains the VQ-VAE (4×4, 7×7 and 14×14 grids; K = 32, 128, 512), then the code writers (conv PixelCNN and small Transformer) that write the code grid. | Codebooks, decoders, writers |
| 5 | **Stage D2** | Runs the code-level tests (hand-off, scheduled sampling, inpainting) and builds the final speed-vs-FID table. | Results table, final figures |

**Headline result:** a 7×7 code grid means the writer takes 49 steps instead of 784. This gives 5.5 ms per image instead of 0.77 s (about 140× faster), with FID 96 against 404 for the pixel model (142 if pixels are sampled instead of taking the mean).

### Stage summary

| Stage | What it builds | Needs | Key outputs |
| :---: | --- | --- | --- |
| **A** | Gated PixelCNN (Mask A on the first layer, Mask B after, two stacks to remove the blind spot). Class-conditional through label dropout. | Real images | Exact bits per dimension (bpd), samples, conditional images |
| **B** | Plain VAE (blurry baseline) and VAE with a PixelCNN decoder. KL annealing, free bits and a β sweep. | Real images | ELBO bound, KL curves, active units |
| **C** (step 1) | VQ-VAE with EMA codebook updates, commitment loss and dead-code restarts. Grids 4×4, 7×7, 14×14; codebooks K = 32, 128, 512. | Real images | Encoder, decoder, codebook, H×H code grids |
| **C** (step 2) | Two code writers: masked-convolution PixelCNN and a small causal Transformer. | Code grids only | New code grids, then new images via the same decoder |
| **D1** | Shared evaluation module (classifier and classifier-feature FID), pixel-side hand-off curve, inpainting. | Stage A | RQ1 (pixel side), RQ5 |
| **D2** | Code-side hand-off, writer comparison, scheduled sampling, speed vs. FID, final table. | Stage C | RQ1 (code side), RQ2, RQ4, final comparison |

---

## 5. Research Questions

| # | Question | Where answered |
| :---: | --- | --- |
| **RQ1** (main) | Do shorter code sequences reduce exposure bias? | D1 + D2 hand-off study |
| **RQ2** | How much sampling speed is gained, and how much quality is lost? | D2 speed vs. FID |
| **RQ3** | Does a strong decoder ignore the latent code (posterior collapse), and do KL annealing, free bits or a β sweep fix it? | Stage B |
| **RQ4** | Is a causal Transformer a better code writer than a masked-convolution model? | Stage C + D2 |
| **RQ5** | Can a left-to-right model fill a hole in an image, and does the hole's position matter? | D1 inpainting |

---

## 6. Key Results

All numbers are on Fashion-MNIST, a Tesla T4, **a single seed (0)**, and a custom classifier-feature FID computed on 1,000 samples. See [Limitations](#11-limitations) before over-reading small differences.

### 6.1 Final comparison (RQ2)

Likelihoods are on the test set. Times are per image (batch 64, naive sampling loops).

| Model | Steps | NLL (bpd) | NLL type | Time / image | Speed-up | FID (mean image) | FID (sampled pixels) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| A: PixelCNN | 784 | **2.772** | exact | 0.771 s | 1× | – | 404.2 |
| B: plain VAE | 1 | 3.495 | upper bound | 0.1 ms | – | not computed | not computed |
| B: VAE + PixelCNN decoder (β = 2) | 784 | 3.005 | upper bound | 0.170 s | 4.5× | not computed | not computed |
| C: 4×4, conv writer | 16 | 3.418 | upper bound | 2.1 ms | 370× | 148.9 | 206.6 |
| C: 4×4, Transformer | 16 | 3.420 | upper bound | 0.9 ms | **870×** | 168.2 | 208.3 |
| **C: 7×7, conv writer** | **49** | 3.325 | upper bound | 5.5 ms | **140×** | **95.7** | **142.1** |
| C: 7×7, Transformer | 49 | 3.334 | upper bound | 2.6 ms | 300× | 145.1 | 185.2 |
| C: 14×14, conv writer | 196 | 3.303 | upper bound | 27.6 ms | 28× | 307.1 | 321.2 |
| C: 14×14, Transformer | 196 | 3.326 | upper bound | 16.5 ms | 47× | 186.6 | 205.7 |

**Takeaway:** the **7×7 convolutional writer is the best trade-off**: about **140× faster** than the pixel model with the **best unconditional FID (95.7 vs. 404.2)**. The price is likelihood: its upper bound is about 3.3 bpd versus an exact 2.77 for the pixel model.

### 6.2 Exposure bias against sequence length (RQ1, main question)

FID drop when the model must continue from its own output after keeping **no** real positions (f = 0), measured against each model's own f = 1 value:

| Model | Sequential steps | FID drop at f = 0 | Area under drop curve |
| --- | ---: | ---: | ---: |
| Pixel PixelCNN | 784 | 393.0 | 134.1 |
| 14×14, conv writer | 196 | 292.5 | 95.1 |
| 14×14, Transformer | 196 | 172.0 | 67.4 |
| 7×7, conv writer | 49 | 45.7 | 14.6 |
| 7×7, Transformer | 49 | 95.1 | 38.1 |
| 4×4, conv writer | 16 | −1.1 | −1.9 |
| 4×4, Transformer | 16 | 18.3 | 13.0 |

**Takeaway:** the drop shrinks steadily as the sequence gets shorter, which matches the exposure-bias hypothesis. It is **consistent evidence, not proof**: shorter grids also have lower reconstruction ceilings, and the measure mixes exposure bias with loss of real context and writer quality.

### 6.3 Answers at a glance

| RQ | Finding |
| :---: | --- |
| **RQ1** | Yes in direction. FID drop falls from 393 (784 pixels) to 293 / 172 (196 codes), 46 / 95 (49 codes), about 0 (16 codes). Confounded by reconstruction ceilings; single seed. |
| **RQ2** | Sampling falls from 0.77 s to 5.5 ms (7×7 conv). The cost is a worse likelihood bound (about 3.3 vs. 2.77 bpd) and a reconstruction ceiling that limits detail. |
| **RQ3** | **No collapse observed** with the small PixelCNN decoder. The decoder lowered the bound by 0.47 bpd and cut KL from 41 to 17 nats; every run kept all 16 units active except β = 4 (5 of 16). KL annealing and free bits gave no benefit; **β = 2** gave the best bound (3.005). Result is specific to this small decoder. |
| **RQ4** | **No consistent winner.** Conv writer has better likelihood everywhere; the Transformer samples about 1.7–2.3× faster; hand-off results are mixed. Neither was tuned. |
| **RQ5** | Yes. Top holes are filled slightly worse than bottom holes (MAE 0.158 vs. 0.119 at 10×10; accuracy 0.820 vs. 0.876 at 14×14). Small and confounded by region difficulty. |

### 6.4 Other findings

- **Pixel model:** exact test NLL of **2.772 bpd** (2.740 conditional), against the 8 bpd uniform baseline. All causality tests pass, and the gated two-stack design removes the blind spot that a plain masked convolution has.
- **VQ-VAE:** all nine configurations used 100% of their codebook. A finer grid helps reconstruction more than a bigger codebook does.
- **Scheduled sampling:** small and mixed effect, and there is no p = 0 control, so we **do not claim** it mitigates exposure bias here.

---

## 7. Figures

| | |
| --- | --- |
| **Pixel model samples** (class-conditional) | **Exposure-bias hand-off curves** (RQ1) |
| <img src="Figures/samples_cond_T1.0.png" alt="Class-conditional PixelCNN samples" width="420"> | <img src="Figures/d2_rq1_handoff_drop.png" alt="Hand-off drop against fraction of real positions" width="420"> |
| **Speed vs. FID trade-off** (RQ2) | **Inpainting examples** (RQ5) |
| <img src="Figures/final_tradeoff_time_vs_fid.png" alt="Sampling time against FID" width="420"> | <img src="Figures/d1_inpaint_s10_top.png" alt="Inpainting examples, 10x10 hole at the top" width="420"> |

<details>
<summary><b>More figures</b> (blind spot, unconditional samples, Stage B, VQ-VAE codes, scheduled sampling, more inpainting)</summary>

<br>

**Blind-spot test (Stage A)**
<img src="Figures/receptive_field.png" alt="Gated two-stack vs plain masked-conv receptive field" width="760">

**Stage A training curves**
<img src="Figures/bpd_curves.png" alt="Gated PixelCNN bits per dimension curves" width="560">

**Unconditional samples**
<img src="Figures/samples_uncond_T1.png" alt="Unconditional PixelCNN samples" width="560">

**Stage B training curves (KL, reconstruction, bound)**
<img src="Figures/curves_group1_fixes.png" alt="Stage B: baseline vs strong decoder" width="760">
<img src="Figures/curves_group2_beta_sweep.png" alt="Stage B: beta sweep" width="760">

**Stage B diagnostics (reconstructions vs prior samples)**
<img src="Figures/strong_beta1_prior_vs_posterior.png" alt="Stage B reconstructions and prior samples" width="760">
<img src="Figures/strong_beta1_interpolation.png" alt="Stage B latent interpolation" width="760">

**VQ-VAE code usage**
<img src="Figures/code_usage_histograms.png" alt="Code usage histograms for all grid and codebook sizes" width="760">

**VQ-VAE 7×7 conv writer samples**
<img src="Figures/samples_g7_k128_convprior.png" alt="Samples from the 7x7 conv writer" width="460">

**Scheduled sampling against the original writer**
<img src="Figures/d2_scheduled_sampling.png" alt="Scheduled sampling comparison" width="760">

**Inpainting: bottom hole and larger 14×14 holes**
<img src="Figures/d1_inpaint_s10_bottom.png" alt="Inpainting, 10x10 hole at the bottom" width="760">
<img src="Figures/d1_inpaint_s14_middle.png" alt="Inpainting, 14x14 hole in the middle" width="760">

</details>
---

## 8. Getting Started

### Requirements

- A Google account with Google Drive (checkpoints and shared modules are stored there)
- Google Colab (the free **T4 GPU** tier is enough)
- Python 3.10+ and PyTorch (preinstalled on Colab)

### Run order

The stages depend on each other only through Google Drive, so a disconnect costs one stage, not the project.

| Order | Notebook | Depends on | Approx. time on T4 |
| :---: | --- | --- | --- |
| 1 | `Stage_A_PixelCNN` | none | about 58 min training |
| 2 | `Stage_D1_Eval_Tools_and_Pixel_Model` | Stage A | about 33 min hand-off sampling |
| 3 | `Stage_B_VAE_PixelCNN_Decoder` | none | 9 runs of about 5 min each |
| 4 | `Stage_C_VQVAE_and_Code_Writers` | none | VQ-VAEs about 1.5 min each; writers 1–6 min each |
| 5 | `Stage_D2_Code_Hybrids_and_Final_Comparison` | Stage C, plus D1 outputs for the final table | scheduled-sampling fine-tune about 15 min |

> Run **D1 before D2**: D1 saves the shared evaluation module (`stage_d_shared.py`), the classifier and the real-test statistics that D2 and the final table reuse.

### Quick start

1. Clone the repository and upload it (or mount it) in Google Drive.
2. Open a notebook in Colab: **Runtime → Change runtime type → T4 GPU**.
3. Mount Drive when prompted and run the notebook top to bottom.
4. Each notebook prints its closed-form and unit-test checks **before** training. If a check fails, stop and fix it first.

### Reproducibility notes

- Seed `0`; data split 55,000 train / 5,000 validation / 10,000 test.
- fp16 mixed precision (losses are computed in fp32).
- Checkpoints (model, optimizer, random state) are saved to Drive every 500 steps and resume automatically.
- Temperature 1 for all sampling.
- Record the GPU type and wall-clock time of each run; free-tier hardware varies.

---

## 10. Evaluation Protocol

| Measure | What it tells us | Notes |
| --- | --- | --- |
| **Bits per dimension (bpd)** | How well the model predicts real images (lower is better; 8 bpd is the "know nothing" baseline) | **Exact** for the PixelCNN; an **upper bound** for VAE and VQ-VAE, and never called exact |
| **Sampling time per image** | Generation speed | Batch 64, T4, GPU synchronised, warm-up excluded, naive loops |
| **Classifier-feature FID** | Closeness of generated images to real ones | Small CNN (92.6% test accuracy) features, Fréchet distance to all 10,000 real test images. **Custom FID; not comparable with published Inception-based FID.** Real training images score 9.7 (floor), uniform noise 1,368.8 (ceiling) at n = 1,000 |
| **Hand-off protocol (RQ1)** | Quality when the model continues from its own guesses | Keep the first *t = round(f·L)* real positions, sample the rest, decode, score. f ∈ {0, 0.25, 0.5, 0.75, 1}; drop measured against each model's own f = 1 value |
| **Inpainting (RQ5)** | Hole filling quality | 500 validation images, 10×10 or 14×14 hole at the top, middle or bottom; accuracy, MAE inside the hole, confidence |
| **KL, active units (RQ3)** | Whether the latent code is used | Collapse flagged if KL < 1 nat or no active unit |
| **Reconstruction error** | Detail lost by the compressor | VQ-VAE grid and codebook ablations |

### Model sizes

| Stage | Model | Parameters | Training |
| :---: | --- | ---: | --- |
| A | Gated PixelCNN, 10 layers × 96 channels | 1.96 M | 25 epochs, 58 min |
| B | Plain VAE, z ∈ R¹⁶ | 0.28 M | 10 epochs, 1.0 min |
| B | VAE with PixelCNN decoder (5 layers × 48 channels) | 0.41 M | 10 epochs, 5.3 min per run |
| C | VQ-VAE, D = 64, grids 4 / 7 / 14 | 0.20–0.40 M | 12 epochs, about 1.5 min per run |
| C | Masked-convolution writer (6 gated layers × 96 channels) | 1.08–1.14 M | 20 epochs |
| C | Causal Transformer writer (4 layers, d = 128, 4 heads) | 0.81–0.93 M | 20 epochs |

---

## 11. Limitations

We read the results as **consistent evidence, not proof**.

- **Statistics.** One seed per configuration, FID on 1,000 samples (biased at small n), and no confidence intervals. Differences below roughly 10–20 FID points are within noise.
- **Custom FID.** Meaningful only within this project.
- **Mean images vs. samples.** Code models are shown with smooth mean-mode images and with sampled pixels; the sampled-pixel comparison is the fairer one, and the code models still win there.
- **Confounded exposure-bias measure.** The hand-off drop mixes exposure bias with less real context and writer quality, and shorter grids have lower reconstruction ceilings. Our experiment cannot separate these.
- **Weak VQ-VAE decoder.** Pixels are independent given the codes, which limits reconstruction and the likelihood bound.
- **Small models, short training.** All models are small and trained for minutes. The Stage B decoder in particular is small, so "no collapse observed" is **not** the same as "collapse does not occur".
- **Partial coverage.** Codebook size was varied only at 7×7; FID was computed only for K = 128. Class accuracy of conditional samples, the MNIST sanity check, the larger-decoder collapse run and the CIFAR-10 stretch goal were not completed.
- **Timing.** Naive loops without key-value caching on a shared free-tier GPU. The relative ordering is more reliable than the exact ratios.

---

## 12. Future Work

- **More seeds.** Repeat the main experiments with multiple seeds and report FID confidence intervals.
- **Controls for scheduled sampling.** Add a p = 0 control (fine-tuning without scheduled sampling) to separate its effect from simply training longer.
- **Stronger Stage B decoder.** Try a larger PixelCNN decoder (10 layers x 96 channels) to test whether posterior collapse appears and which fixes work.
- **Wider evaluation.** Report FID for the pixel model at lower sampling temperatures (applied equally to the hybrids) and for codebook sizes other than K = 128.
- **Cleaner exposure-bias test.** Add a per-position comparison of the NLL on real data and on the model's own samples, and a control for how much real context the model sees, because the hand-off drop mixes both effects.
- **Sharper hybrid samples.** Test a PixelCNN decoder on top of the VQ-VAE, which may sharpen samples at a cost in speed.
- **Fairer speed comparison and conditioning.** Add key-value caching for the Transformer code writer, and a class-conditional hybrid.
- **Stretch goal.** VQ-VAE with a PixelCNN prior on CIFAR-10 (8x8 grid).

---

## 13. Citation

If you use this work, please cite it as:

```bibtex
@misc{pixarlite2026,
  title  = {PixAR-Lite: Fast and Sharp Image Generation by Compressing First},
  author = {Tasnuba Mehjabin},
  year   = {2026},
  note   = {Generative AI report},
  url    = {https://github.com/Tasnuba-Mehjabin/pixar-lite}
}
```

---

## 14 References

### Autoregressive image models (Stage A, code writer)
- A. van den Oord, N. Kalchbrenner, K. Kavukcuoglu. [Pixel Recurrent Neural Networks](https://arxiv.org/abs/1601.06759). ICML 2016. *(raster-order factorization, masked convolutions, bits per dimension)*
- A. van den Oord, N. Kalchbrenner, L. Espeholt, K. Kavukcuoglu, O. Vinyals, A. Graves. [Conditional Image Generation with PixelCNN Decoders](https://arxiv.org/abs/1606.05328). NeurIPS 2016. *(Gated PixelCNN, vertical and horizontal stacks, class conditioning)*
- T. Salimans, A. Karpathy, X. Chen, D. P. Kingma. [PixelCNN++: Improving the PixelCNN with Discretized Logistic Mixture Likelihood and Other Modifications](https://arxiv.org/abs/1701.05517). ICLR 2017.
- A. Vaswani et al. [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS 2017. *(causal Transformer used as a code writer)*

### Variational autoencoders (Stage B)
- D. P. Kingma, M. Welling. [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114). ICLR 2014. *(ELBO, reparameterization trick)*
- D. P. Kingma, M. Welling. [An Introduction to Variational Autoencoders](https://arxiv.org/abs/1906.02691). Foundations and Trends in Machine Learning, 2019.
- I. Higgins et al. beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework. ICLR 2017. *(beta sweep)*
- I. Gulrajani et al. [PixelVAE: A Latent Variable Model for Natural Images](https://arxiv.org/abs/1611.05013). ICLR 2017. *(related work: autoregressive decoder with a latent code)*
- X. Chen, D. P. Kingma, T. Salimans, et al. [Variational Lossy Autoencoder](https://arxiv.org/abs/1611.02731). ICLR 2017. *(related work: strong decoders and posterior collapse)*

### Discrete latent codes (Stage C)
- A. van den Oord, O. Vinyals, K. Kavukcuoglu. [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937). NeurIPS 2017. *(VQ-VAE, straight-through estimator, commitment loss, EMA codebook)*
- A. Razavi, A. van den Oord, O. Vinyals. [Generating Diverse High-Fidelity Images with VQ-VAE-2](https://arxiv.org/abs/1906.00446). NeurIPS 2019. *(autoregressive priors over discrete codes)*

### Exposure bias and evaluation (Stage D)
- S. Bengio, O. Vinyals, N. Jaitly, N. Shazeer. [Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks](https://arxiv.org/abs/1506.03099). NeurIPS 2015. *(exposure bias and its mitigation)*
- M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler, S. Hochreiter. [GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium](https://arxiv.org/abs/1706.08500). NeurIPS 2017. *(FID; this project uses a variant with features from a Fashion-MNIST classifier)*

### Data and tools
- H. Xiao, K. Rasul, R. Vollgraf. [Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms](https://arxiv.org/abs/1708.07747). 2017.
- D. P. Kingma, J. Ba. [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980). ICLR 2015.
- A. Paszke et al. [PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703). NeurIPS 2019.

### Books and course material
- J. M. Tomczak. *Deep Generative Modeling*. Springer, 2022.
- S. J. D. Prince. *Understanding Deep Learning*. MIT Press, 2023. (chapter on variational autoencoders)
- I. Goodfellow, Y. Bengio, A. Courville. *Deep Learning*. MIT Press, 2016. (Ch. 20)

---

