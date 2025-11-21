"""
Dynamic texture interpolation with interesting transition curves

Instead of simple linear fade, use curves that make textures "mutate"
"""

import torch
from torchvision.utils import save_image
from PIL import Image
import os
from tqdm import tqdm
import numpy as np
import math

from dit_texture import DiT_Texture, GaussianDiffusion


def ddim_sample_from_noise(model, diffusion, noise, class_labels, device, ddim_steps=100):
    """Generate image from specific noise"""
    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    img = noise.clone()

    for i in tqdm(timesteps, desc='Generating', leave=False):
        t_tensor = torch.full((img.shape[0],), i, device=device, dtype=torch.long)
        predicted_noise = model(img, t_tensor, class_labels)

        alpha_t = diffusion.alphas_cumprod[i]
        alpha_t_prev = diffusion.alphas_cumprod[timesteps[timesteps.index(i) + 1]] if i != timesteps[-1] else torch.tensor(1.0, device=device)

        pred_x0 = (img - torch.sqrt(1 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)
        pred_x0 = torch.clamp(pred_x0, -1, 1)

        dir_xt = torch.sqrt(1 - alpha_t_prev) * predicted_noise
        img = torch.sqrt(alpha_t_prev) * pred_x0 + dir_xt

    return img


def slerp(v0, v1, t):
    """Spherical linear interpolation"""
    v0_flat = v0.flatten()
    v1_flat = v1.flatten()

    v0_norm = v0_flat / (v0_flat.norm() + 1e-8)
    v1_norm = v1_flat / (v1_flat.norm() + 1e-8)

    dot = (v0_norm * v1_norm).sum()
    dot = torch.clamp(dot, -1.0, 1.0)

    theta = torch.acos(dot)

    if theta.abs() < 1e-3:
        result = (1 - t) * v0_flat + t * v1_flat
    else:
        result = (torch.sin((1 - t) * theta) / torch.sin(theta)) * v0_flat + \
                 (torch.sin(t * theta) / torch.sin(theta)) * v1_flat

    return result.reshape(v0.shape)


# ============================================================================
# Interpolation Curves (the key to interesting transitions!)
# ============================================================================

def linear_curve(t):
    """Simple linear: 0 -> 1"""
    return t


def ease_in_out(t):
    """Smooth ease in and out (S-curve)"""
    return 3*t**2 - 2*t**3


def ease_in_out_cubic(t):
    """Stronger S-curve"""
    if t < 0.5:
        return 4 * t**3
    else:
        return 1 - pow(-2 * t + 2, 3) / 2


def overshoot(t):
    """Overshoots then settles (elastic feel)"""
    return t + 0.3 * math.sin(t * math.pi)


def bounce(t):
    """Bounces before settling"""
    if t < 0.5:
        return 2 * t**2
    else:
        return 1 - pow(-2 * t + 2, 2) / 2


def wave(t):
    """Wave-like transition"""
    return t + 0.2 * math.sin(t * math.pi * 3)


def stepped(t, steps=5):
    """Discrete steps (mutation-like)"""
    return math.floor(t * steps) / steps


def elastic(t):
    """Elastic overshoot"""
    c4 = (2 * math.pi) / 3
    if t == 0 or t == 1:
        return t
    return pow(2, -10 * t) * math.sin((t * 10 - 0.75) * c4) + 1


def exponential(t):
    """Slow start, fast end"""
    return t**3


def logarithmic(t):
    """Fast start, slow end"""
    return 1 - (1 - t)**3


# ============================================================================
# Multi-path interpolation (makes it look like mutation)
# ============================================================================

def multi_path_interpolation(noise1, noise2, class_emb1, class_emb2, steps=50, curve='ease_in_out'):
    """
    Create interesting transition by varying which aspect changes when

    Returns: list of (noise, class_emb) tuples
    """
    curves = {
        'linear': linear_curve,
        'ease_in_out': ease_in_out,
        'ease_in_out_cubic': ease_in_out_cubic,
        'overshoot': overshoot,
        'bounce': bounce,
        'wave': wave,
        'elastic': elastic,
        'exponential': exponential,
        'logarithmic': logarithmic,
    }

    curve_fn = curves.get(curve, ease_in_out)

    path = []
    original_shape = noise1.shape

    for i in range(steps):
        t_linear = i / (steps - 1)

        # Apply curve to get non-linear t
        t_curved = curve_fn(t_linear)

        # Different curves for noise vs class
        # This creates the "mutation" effect!
        t_noise = t_curved
        t_class = curve_fn(t_linear)  # Can use different curve

        # Interpolate noise
        interp_noise = slerp(noise1, noise2, t_noise)
        interp_noise = interp_noise.reshape(original_shape)

        # Interpolate class embedding
        interp_class = slerp(class_emb1, class_emb2, t_class)

        path.append((interp_noise, interp_class))

    return path


def offset_interpolation(noise1, noise2, class_emb1, class_emb2, steps=50, offset=0.3):
    """
    Noise and class change at different times
    Creates a "lead-lag" effect where one aspect changes before the other
    """
    path = []
    original_shape = noise1.shape

    for i in range(steps):
        t = i / (steps - 1)

        # Offset the curves
        t_noise = max(0, min(1, t - offset))  # Lags behind
        t_class = max(0, min(1, t + offset))  # Leads ahead

        # Clamp
        t_noise = max(0, min(1, t_noise / (1 - offset) if offset < 0 else t_noise))
        t_class = max(0, min(1, t_class / (1 + offset) if offset > 0 else t_class))

        interp_noise = slerp(noise1, noise2, t_noise)
        interp_noise = interp_noise.reshape(original_shape)

        interp_class = slerp(class_emb1, class_emb2, t_class)

        path.append((interp_noise, interp_class))

    return path


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Dynamic texture interpolation')
    parser.add_argument('--checkpoint', default='checkpoints/dit_texture_128_checkpoint_1.pt')
    parser.add_argument('--texture1', type=str, default='striped')
    parser.add_argument('--texture2', type=str, default='dotted')
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--curve', default='ease_in_out',
                       choices=['linear', 'ease_in_out', 'ease_in_out_cubic', 'overshoot',
                               'bounce', 'wave', 'elastic', 'exponential', 'logarithmic', 'offset'],
                       help='Transition curve')
    parser.add_argument('--output', default='dynamic_interpolation')
    parser.add_argument('--seed1', type=int, default=42)
    parser.add_argument('--seed2', type=int, default=123)
    parser.add_argument('--ddim_steps', type=int, default=100)
    args = parser.parse_args()

    TEXTURE_CATEGORIES = [
        'banded', 'blotchy', 'braided', 'bubbly', 'bumpy', 'chequered',
        'cobwebbed', 'cracked', 'crosshatched', 'crystalline', 'dotted',
        'fibrous', 'flecked', 'freckled', 'frilly', 'gauzy', 'grid',
        'grooved', 'honeycombed', 'interlaced', 'knitted', 'lacelike',
        'lined', 'marbled', 'matted', 'meshed', 'paisley', 'perforated',
        'pitted', 'pleated', 'polka-dotted', 'porous', 'potholed',
        'scaly', 'smeared', 'spiralled', 'sprinkled', 'stained',
        'stratified', 'striped', 'studded', 'swirly', 'veined',
        'waffled', 'woven', 'wrinkled', 'zigzagged'
    ]

    print("="*60)
    print("Dynamic Texture Interpolation")
    print("="*60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint.get('config', {})
    img_size = config.get('img_size', 128)

    model = DiT_Texture(
        img_size=img_size,
        patch_size=config.get('patch_size', 8),
        in_channels=3,
        hidden_size=config.get('hidden_size', 384),
        depth=config.get('depth', 8),
        num_heads=config.get('num_heads', 6),
        mlp_ratio=4.0,
        num_classes=config.get('num_classes', 47)
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Setup diffusion
    diffusion = GaussianDiffusion(timesteps=1000, beta_schedule='cosine')
    diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)

    # Get classes
    class1_idx = TEXTURE_CATEGORIES.index(args.texture1) if args.texture1 in TEXTURE_CATEGORIES else 0
    class2_idx = TEXTURE_CATEGORIES.index(args.texture2) if args.texture2 in TEXTURE_CATEGORIES else 1

    print(f"\n{args.texture1} -> {args.texture2}")
    print(f"Curve: {args.curve}")
    print(f"Steps: {args.steps}\n")

    # Generate noises
    torch.manual_seed(args.seed1)
    noise1 = torch.randn(1, 3, img_size, img_size, device=device)
    torch.manual_seed(args.seed2)
    noise2 = torch.randn(1, 3, img_size, img_size, device=device)

    # Get class embeddings
    with torch.no_grad():
        class_emb1 = model.y_embedder(torch.tensor([class1_idx], device=device))
        class_emb2 = model.y_embedder(torch.tensor([class2_idx], device=device))

    # Create interpolation path
    if args.curve == 'offset':
        path = offset_interpolation(noise1, noise2, class_emb1, class_emb2, args.steps, offset=0.3)
    else:
        path = multi_path_interpolation(noise1, noise2, class_emb1, class_emb2, args.steps, args.curve)

    # Generate images
    print("Generating textures...")
    results = []

    original_forward = model.y_embedder.forward

    for noise, class_emb in tqdm(path):
        def custom_forward(labels):
            return class_emb

        model.y_embedder.forward = custom_forward

        with torch.no_grad():
            sample = ddim_sample_from_noise(
                model, diffusion,
                noise.unsqueeze(0) if noise.dim() == 3 else noise,
                torch.tensor([0], device=device),
                device,
                ddim_steps=args.ddim_steps
            )

        results.append(sample)

    model.y_embedder.forward = original_forward

    # Save
    os.makedirs(args.output, exist_ok=True)
    frames_dir = os.path.join(args.output, 'frames')
    os.makedirs(frames_dir, exist_ok=True)

    for i, sample in enumerate(results):
        sample = (sample + 1) / 2
        save_image(sample, os.path.join(frames_dir, f'frame_{i:03d}.png'))

    # Grid
    all_samples = torch.cat(results, dim=0)
    all_samples = (all_samples + 1) / 2
    grid_path = os.path.join(args.output, f'{args.texture1}_to_{args.texture2}_{args.curve}.png')
    save_image(all_samples, grid_path, nrow=min(10, args.steps))

    # Video
    try:
        import subprocess
        video_path = os.path.join(args.output, f'{args.texture1}_to_{args.texture2}_{args.curve}.mp4')
        cmd = [
            'ffmpeg', '-y', '-framerate', '10',
            '-i', os.path.join(frames_dir, 'frame_%03d.png'),
            '-vf', 'fps=10,format=yuv420p',
            '-c:v', 'libx264', '-crf', '18',
            video_path
        ]
        subprocess.run(cmd, capture_output=True)
        print(f"\nVideo: {video_path}")
    except:
        pass

    print(f"Grid: {grid_path}")
    print(f"Frames: {frames_dir}/")
    print("\nTry different curves:")
    print("  --curve elastic     (bouncy mutation)")
    print("  --curve wave        (wavy transition)")
    print("  --curve offset      (lead-lag effect)")
    print("  --curve exponential (slow then fast)")


if __name__ == '__main__':
    main()
