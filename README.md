# Tutorial 12 — Basic Autoencoders (PyTorch)

A convolutional autoencoder for **MNIST**, implemented in **PyTorch** (the handout uses TensorFlow/Keras), plus the task:
**improving the model with different architectures** to get better reconstructions.

![Handout results](results/figures/handout_results.png)

| Model | Code size | PSNR | SSIM | Digit classifier on reconstructions |
|---|---:|---:|---:|---:|
| Handout conv AE (50 epochs) | 3,136 (no real compression) | 31.05 dB | 0.994 | 98.8 % |
| Simple dense AE | 32 | 20.98 dB | 0.898 | 95.1 % |
| **Improved: deeper conv AE + batch norm** | **32** | **26.65 dB** | **0.979** | **98.7 %** |

**Objectives covered:** architecture of basic autoencoders · implementing one · visualising the results; task: improving the model.

---

## Repository structure

```
tutorial-12-basic-autoencoders-pytorch/
├── ae12/                          # Python package
│   ├── models.py                  # HandoutConvAE, DenseAE, ConvBottleneckAE, DeepConvAE, helper classifier
│   ├── train.py                   # training loop (input = target), helper-classifier training
│   ├── data.py                    # MNIST loading (train / validation / test)
│   ├── metrics.py                 # MSE, PSNR, SSIM
│   ├── probes.py                  # non-digit test images (noise, shapes, inverted digits)
│   ├── plotting.py
│   └── utils.py
├── scripts/
│   ├── train_models.py            # trains all models (skips the ones already trained)
│   └── evaluate_models.py         # test metrics, tables and figures
├── notebooks/
│   └── Tutorial_12_Basic_Autoencoders_PyTorch.ipynb   # walkthrough with outputs and explanations
├── results/
│   ├── models/                    # trained weights
│   ├── histories/                 # training histories
│   ├── figures/
│   ├── evaluation.json
│   └── results_table.md
├── tests/test_ae12.py
├── requirements.txt
└── README.md
```

## Getting started

```bash
git clone https://github.com/Shoaib-Ahmad13/tutorial-12-basic-autoencoders-pytorch.git
cd tutorial-12-basic-autoencoders-pytorch
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/train_models.py       # skips models that are already trained; --retrain trains everything (~1.5 h on CPU)
python scripts/evaluate_models.py    # metrics, tables and figures
pytest -q
```

MNIST is downloaded automatically on the first run. The notebook (open it from inside `notebooks/`) loads the trained weights.

---

## The autoencoder idea

```
input image ──► ENCODER ──► code (latent space) ──► DECODER ──► reconstruction
  784 pixels      compress     few numbers         expand        784 pixels
```

The network is trained to reproduce **its own input** (`fit(x_train, x_train)`). If the code is smaller than the image, the encoder must keep only
the essential information and the decoder must learn what digits look like.

## Handout model (PyTorch)

| Part | Layers | Shape |
|---|---|---|
| Encoder | Conv(32, 3×3, ReLU, same) → MaxPool 2 → Conv(64, 3×3, ReLU, same) → MaxPool 2 | 28×28×1 → 7×7×64 |
| Decoder | Conv(64, 3×3, ReLU) → UpSample 2 → Conv(32, 3×3, ReLU) → UpSample 2 → Conv(1, 3×3, sigmoid) | 7×7×64 → 28×28×1 |

74,497 parameters (identical to Keras). Adam + binary cross-entropy (the handout does not show the compile step), 50 epochs, batch 128,
shuffle. Final validation loss 0.0630; test PSNR 31.05 dB, SSIM 0.994.

**Evaluation.** Besides showing the original and reconstructed images, reconstructions are measured with **PSNR** (dB) and **SSIM** (0–1), and a
**digit classifier trained on the original images** (98.8 % test accuracy) is run on the reconstructions to check that they keep the digit's identity.

### Observations about the handout code

1. **Text vs code.** The text describes "a dense layer to create the latent space" and "transposed convolutions", but the code uses max-pooling and
   `UpSampling2D` without a dense layer. Both are implemented here (`HandoutConvAE` = the code, `ConvBottleneckAE` = the text).
2. **No real bottleneck.** The encoded representation is the 7×7×64 feature map = **3,136 numbers, 4× more than the 784 input pixels**. The model
   does not need to compress, and it largely learns to pass pixels through. Fed images it has never seen, it **copies** shapes (29.7 dB) and
   even inverted black-on-white digits, while a model with a real 32-number bottleneck turns noise and inverted digits into the same digit-like blob:

![Non-digit inputs](results/figures/probes.png)

So reconstruction quality is only meaningful when the code is smaller than the input. **The architectures are compared at the same code size.**

---

## Task — Improving the model

All four models compress each image into **32 numbers (24.5× compression)** and are trained identically (Adam 1e-3, BCE, batch 128, 30 epochs).

| Model | Architecture | Parameters | Test BCE | PSNR | SSIM | Classifier | s / epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| Simple dense AE | 784 → 32 → 784 | 50,992 | 0.0913 | 20.98 dB | 0.898 | 95.1 % | 1 |
| Deep dense AE (**more layers**) | 784-512-256-128 → 32 → mirror | 1,141,296 | 0.0817 | 22.63 dB | 0.943 | 97.6 % | 5 |
| **Convolutional** AE, dense bottleneck (handout text) | Conv s2 → Conv s2 → Dense 32 → Dense → ConvT → ConvT | 241,441 | 0.0717 | 25.12 dB | 0.971 | 98.5 % | 8 |
| **Deeper conv AE + batch norm** | 2 convs per resolution + BN → Dense 32 → mirrored ConvT decoder | 334,433 | **0.0679** | **26.65 dB** | **0.979** | **98.7 %** | 51 |

![Comparison](results/figures/compare_32.png)

![Validation loss](results/figures/val_losses.png)

- **More layers** help a dense autoencoder (+1.7 dB): one linear layer to 32 numbers only captures linear structure (much like PCA).
- **Convolutional layers** give the largest gain (+2.5 dB over the deep dense AE) **with 4.7× fewer parameters**: filters are shared across positions and
  the 2-D layout of strokes is preserved.
- **Deeper convolutional blocks with batch normalisation** add another +1.5 dB. They have the lowest validation loss from the first epoch on, at ~6×
  the training time per epoch.
- At the same compression, the improved model reaches **26.65 dB vs 20.98 dB** for the simplest autoencoder, and its reconstructions are recognised
  almost as well as the original digits (98.7 % vs 98.8 %).

### Code size

| Code size | Compression | PSNR | SSIM | Classifier |
|---:|---:|---:|---:|---:|
| 8 | 98× | 18.86 dB | 0.853 | 93.0 % |
| 16 | 49× | 22.16 dB | 0.939 | 96.9 % |
| 32 | 24.5× | 25.12 dB | 0.971 | 98.5 % |
| 64 | 12.3× | 28.21 dB | 0.987 | 98.9 % |
| 3,136 (handout) | 0.25× | 31.05 dB | 0.994 | 98.8 % |

![Code size](results/figures/code_size.png)

A larger code keeps more detail; choosing it is a trade-off between compression and reconstruction quality.

![Hardest cases](results/figures/worst_cases.png)

The hardest test images for the improved model are unusual handwriting (very thick, thin, slanted or broken strokes). The model reconstructs a more
"typical" version of the digit.

---

## Conclusions

- An autoencoder learns to reproduce its input through a bottleneck; the quality of the reconstruction shows how much information the code keeps.
- The handout model reconstructs MNIST very well (31 dB), but its "code" is larger than the image, so it does not truly compress and also copies inputs
  that are not digits.
- With a genuine 32-number code, **convolutional layers** improve reconstructions far more than adding dense layers, and a **deeper convolutional
  autoencoder with batch normalisation** is best (26.65 dB vs 20.98 dB for the simplest model).

## Reproducibility

Trained on CPU with Python 3.13, PyTorch 2.x and seed 42; each model trained once. Results can differ slightly with other versions or on a GPU.
