# Infinite Texture Scaling with Windowed Attention

This project implements a **Diffusion Transformer (DiT)** capable of generating infinitely scalable textures.

## Key Features

1.  **Windowed Attention (Swin-like):**
    - Replaces standard Global Attention with Local Windowed Attention (8x8 patches).
    - Makes the model **translationally invariant**.
    - Enables training on small images (256x256) and inferring on **arbitrarily large images** (1024x1024, 4k, etc.) without memory exploding ($O(N)$ complexity).

2.  **Rectified Flow Matching:**
    - Uses Flow Matching (Velocity prediction) instead of standard DDPM/DDIM.
    - Allows for straighter generation trajectories and faster sampling (Euler method).

3.  **Rotary Positional Embeddings (RoPE):**
    - Applied locally within windows to handle relative positions.

## Core Files

- `dit_texture_rope.py`: The model architecture (DiT + Windowed Attention + RoPE).
- `flow_matching.py`: The Rectified Flow logic (Velocity target, Euler sampling).
- `train_flow.py`: The training script (Mixed Precision, EMA, Checkpointing).
- `test_scaling.py`: Inference script to generate high-resolution textures.

## Usage

### Training
```bash
python train_flow.py
```
*Configured to train on DTD dataset with `patch_size=8` and `window_size=8`.*

### Generation (Infinite Scaling)
```bash
python test_scaling.py --size 1024 --steps 25
```
*Generates a 1024x1024 texture using the trained model. You can set `--size` to any multiple of 32.*

## Requirements
- Python 3.8+
- PyTorch 2.0+
- CUDA capable GPU