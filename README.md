# 🎵 MIDI Variational Autoencoder

Developed for the **Generative Deep Learning** course  
**M.Sc. Computer Science – University of Pisa**

A deep learning project developed for the **Generative Deep Learning** course (M.Sc. Computer Science, University of Pisa).

The objective of this project is to learn a compact latent representation of symbolic music using a **Convolutional Autoencoder** and a **Variational Autoencoder (VAE)**, allowing both accurate reconstruction of existing MIDI sequences and the generation of new musical samples.

## Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Variational Autoencoder](#variational-autoencoder)
- [Training Strategy](#training-strategy)
- [Results](#results)
- [Design Choices](#design-choices)
- [Repository Structure](#repository-structure)
- [Running the Project](#running-the-project)
- [Future Work](#future-work)

## Installation

Clone the repository and install the required dependencies.

```bash
pip install -r requirements.txt
```
---

# Project Overview

This project implements the complete pipeline required to transform raw MIDI files into a latent representation and generate new symbolic music.

```
                 Raw MIDI files
                        │
                        ▼
              MIDI preprocessing
                        │
                        ▼
         Sparse tensor representation
                        │
                        ▼
      Dense tensor representation
           [17 × 128 × 200]
                        │
                        ▼
      Convolutional Autoencoder
                        │
                        ▼
     Variational Autoencoder (VAE)
                        │
                        ▼
             Latent space sampling
                        │
                        ▼
            Generated MIDI sequences
```

The project was developed incrementally:

1. Build a convolutional Autoencoder capable of accurately reconstructing MIDI windows.
2. Extend the Autoencoder into a Variational Autoencoder.
3. Study the learned latent space.
4. Generate new MIDI sequences from latent samples.

---

# Dataset

The dataset contains approximately **17,000 MIDI files**.

Each song is divided into fixed windows of **10 seconds**.

Every window is converted into a dense tensor having shape

```
[17, 128, 200]
```

where

| Dimension | Meaning |
|-----------|---------|
| 17 | Instrument families (16 melodic families + drums) |
| 128 | MIDI pitches |
| 200 | Temporal frames (20 FPS × 10 seconds) |

Each tensor element stores the **normalized velocity** of a note.

The sparse representation is used on disk to reduce storage requirements, while dense tensors are reconstructed only during training.

---

# Model Architecture

## Autoencoder

The Autoencoder is entirely convolutional.

```
Input Tensor
      │
      ▼
 Convolutional Encoder
      │
      ▼
 Fully Connected Bottleneck
      │
      ▼
 Fully Connected Decoder
      │
      ▼
Transposed Convolutions
      │
      ├────────► Note Head
      │
      └────────► Velocity Head
```

Unlike a traditional Autoencoder, reconstruction is divided into two independent prediction tasks.

### Note Head

Predicts **note presence** using raw logits.

Training uses **Binary Cross Entropy with Logits**.

### Velocity Head

Predicts **normalized note velocities** only for notes that actually exist.

Training uses **Mean Squared Error** computed only on positive notes.

This dual-head architecture significantly reduced false positives and produced noticeably cleaner reconstructions.

---

# Variational Autoencoder

The trained Autoencoder is converted into a Variational Autoencoder by replacing the deterministic latent bottleneck with two independent projections:

- μ(x)
- log σ²(x)

The latent vector is sampled using the **reparameterization trick**

```
z = μ + σ · ε

ε ~ N(0,I)
```

The training objective becomes

```
Reconstruction Loss + β · KL Divergence
```

where β is gradually increased during training (**KL warm-up**) in order to avoid posterior collapse.

---

# Training Strategy

The training pipeline includes several practical improvements:

- CUDA mixed precision (AMP)
- Automatic checkpoint recovery
- Early stopping
- Periodic validation
- Automatic threshold selection
- Best model saving
- Fixed validation subset for reproducible monitoring

The validation procedure searches for the threshold maximizing the F1 score rather than using a fixed value.

---

# Results

## Autoencoder

Best reconstruction performance

- **F1 ≈ 0.717**

The reconstructed melodies are clearly recognizable, with significantly reduced reconstruction noise.

---

## Variational Autoencoder

Best reconstruction performance

- **F1 ≈ 0.728**
- **MAE ≈ 0.078**

The VAE slightly improves reconstruction quality while simultaneously learning a structured latent space.

---

## Latent Space Analysis

Several experiments were performed to analyze the learned latent distribution.

The latent space was compared against:

- theoretical standard normal prior
- empirical prior estimated from validation data
- aggregated posterior

The experiments showed that the learned latent space is **not perfectly isotropic**, and empirical sampling currently produces significantly more coherent musical outputs than sampling directly from the theoretical standard normal prior.

---

# Design Choices

Several design decisions were made during development.

### Dense piano-roll representation

A fixed-size tensor representation simplifies convolutional processing and allows efficient batch training.

### Dual reconstruction heads

Separating note prediction from velocity prediction avoids forcing the network to simultaneously solve two different tasks with a single output.

### KL Warm-up

Gradually increasing β prevents the latent representation from collapsing during the early stages of training.

### Automatic encoded-size computation

Instead of manually computing convolutional output dimensions, the encoder shape is determined automatically during model initialization, making the architecture easier to modify.

---

# Repository Structure

```
midi-vae/
│
├── midi_vae/
│   Core library
│   ├── model.py
│   ├── vae_model.py
│   ├── dataset.py
│   ├── preprocessing.py
│   ├── midi_conversion.py
│   └── vae_loss.py
│
├── scripts/
│   ├── data/
│   ├── training/
│   ├── evaluation/
│   └── generation/
│
├── experiments/
│   Experimental analyses and comparisons
│
├── checkpoints/
│   Trained models
│
├── results/
│   Validation histories and evaluation results
│
├── report/
│
├── presentation/
│
└── tools/
```

---

# Main Dependencies

- Python 3.10+
- PyTorch
- NumPy
- pretty_midi
- matplotlib

---

# Running the Project

### Dataset preprocessing

```bash
python -m scripts.data.preprocess_dataset
```

### Autoencoder training

```bash
python -m scripts.training.train_autoencoder
```

### Variational Autoencoder training

```bash
python -m scripts.training.train_vae
```

### Prior fine-tuning

```bash
python -m scripts.training.finetune_vae_prior
```

### Reconstruction evaluation

```bash
python -m scripts.evaluation.evaluate_autoencoder
python -m scripts.evaluation.evaluate_vae
```

### MIDI generation

```bash
python -m scripts.generation.generate_vae
```

---

# Future Work

Although reconstruction quality is high, unconditional generation can still be improved.

Current directions include:

- improving alignment between the learned latent distribution and the theoretical prior;
- increasing the quality of unconditional latent sampling;
- exploring richer latent regularization strategies;
- investigating more expressive decoder architectures.

---

# Author

**Pietro Celati**

M.Sc. Computer Science

University of Pisa

Generative Deep Learning Project