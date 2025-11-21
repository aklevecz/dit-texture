"""
Snappy interpolation - non-linear easing that holds endpoints longer
"""

import torch
from torchvision.utils import save_image
from PIL import Image
import os
from tqdm import tqdm
import subprocess
import numpy as np

from dit_texture import DiT_Texture, GaussianDiffusion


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


def ease_in_out_cubic(t):
    """Cubic easing - slow at start/end, fast in middle"""
    if t < 0.5:
        return 4 * t * t * t
    else:
        return 1 - pow(-2 * t + 2, 3) / 2


def ease_snap(t, hold_duration=0.4):
    """
    Hold at start and end, snap quickly through middle

    hold_duration: fraction of time to hold at each end (0-0.5)
    e.g., 0.4 means hold at start for 40%, snap through middle 20%, hold at end for 40%
    """
    if t < hold_duration:
        return 0.0  # Hold at start
    elif t > (1.0 - hold_duration):
        return 1.0  # Hold at end
    else:
        # Quick transition in middle
        middle_progress = (t - hold_duration) / (1.0 - 2 * hold_duration)
        # Use steep S-curve for the transition
        return ease_in_out_cubic(middle_progress)


def ddim_sample(model, diffusion, noise, class_label, device, ddim_steps=100):
    """DDIM sampling"""
    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    img = noise.clone()

    for i in tqdm(timesteps, desc='Sampling', leave=False):
        t_tensor = torch.full((img.shape[0],), i, device=device, dtype=torch.long)

        with torch.no_grad():
            predicted_noise = model(img, t_tensor, class_label)

        alpha_t = diffusion.alphas_cumprod[i]
        alpha_t_prev = diffusion.alphas_cumprod[timesteps[timesteps.index(i) + 1]] if i != timesteps[-1] else torch.tensor(1.0, device=device)

        pred_x0 = (img - torch.sqrt(1 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)
        pred_x0 = torch.clamp(pred_x0, -1, 1)

        dir_xt = torch.sqrt(1 - alpha_t_prev) * predicted_noise
        img = torch.sqrt(alpha_t_prev) * pred_x0 + dir_xt

    return img


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Snappy interpolation with hold-snap-hold')
    parser.add_argument('--checkpoint', default='checkpoints/dit_texture_128_checkpoint_1.pt')
    parser.add_argument('--texture', type=str, default='striped')
    parser.add_argument('--num_pairs', type=int, default=10, help='Number of texture pairs to interpolate')
    parser.add_argument('--frames_per_pair', type=int, default=20, help='Frames for each A->B transition')
    parser.add_argument('--hold_duration', type=float, default=0.35, help='Fraction to hold at endpoints (0-0.5)')
    parser.add_argument('--output', default='snappy_interpolation')
    parser.add_argument('--seed_start', type=int, default=0)
    parser.add_argument('--seed_step', type=int, default=3000)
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
    print("Snappy Interpolation - Hold-Snap-Hold")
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

    # Diffusion
    diffusion = GaussianDiffusion(timesteps=1000, beta_schedule='cosine')
    diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)

    # Class
    class_idx = TEXTURE_CATEGORIES.index(args.texture)
    class_label = torch.tensor([class_idx], device=device)

    print(f"\nTexture: {args.texture}")
    print(f"Pairs: {args.num_pairs}")
    print(f"Frames per transition: {args.frames_per_pair}")
    print(f"Hold duration: {args.hold_duration*100:.0f}% at each end")
    print(f"Total frames: {args.num_pairs * args.frames_per_pair}")

    # Generate noise pairs
    print("\nGenerating noise pairs...")
    noise_samples = []
    for i in range(args.num_pairs + 1):  # +1 because we need n+1 samples for n pairs
        seed = args.seed_start + (i * args.seed_step)
        torch.manual_seed(seed)
        noise = torch.randn(1, 3, img_size, img_size, device=device)
        noise_samples.append(noise)

    # Output
    os.makedirs(args.output, exist_ok=True)
    frames_dir = os.path.join(args.output, 'frames')
    os.makedirs(frames_dir, exist_ok=True)

    print("\nGenerating frames with snappy interpolation...")

    frame_idx = 0
    for pair_idx in tqdm(range(args.num_pairs)):
        noise1 = noise_samples[pair_idx]
        noise2 = noise_samples[pair_idx + 1]

        for i in range(args.frames_per_pair):
            # Linear progress through this pair
            t_linear = i / (args.frames_per_pair - 1) if args.frames_per_pair > 1 else 0.5

            # Apply snappy easing
            t_eased = ease_snap(t_linear, args.hold_duration)

            # Interpolate noise
            interp_noise = slerp(noise1, noise2, t_eased)

            # Generate
            with torch.no_grad():
                img = ddim_sample(model, diffusion, interp_noise, class_label, device, args.ddim_steps)

            # Save
            sample = (img + 1) / 2
            save_image(sample, os.path.join(frames_dir, f'frame_{frame_idx:04d}.png'))
            frame_idx += 1

            torch.cuda.empty_cache()

    # Grid (sample key frames)
    print("\nCreating grid and video...")
    sample_indices = list(range(0, frame_idx, args.frames_per_pair))
    frame_tensors = []
    for i in sample_indices:
        frame = Image.open(os.path.join(frames_dir, f'frame_{i:04d}.png'))
        import torchvision.transforms as T
        frame_tensors.append(T.ToTensor()(frame))

    grid_tensor = torch.stack(frame_tensors)
    grid_path = os.path.join(args.output, f'{args.texture}_snappy_grid.png')
    save_image(grid_tensor, grid_path, nrow=min(5, len(sample_indices)))

    # Video
    try:
        video_path = os.path.join(args.output, f'{args.texture}_snappy.mp4')
        cmd = [
            'ffmpeg', '-y', '-framerate', '10',
            '-i', os.path.join(frames_dir, 'frame_%04d.png'),
            '-vf', 'fps=10,format=yuv420p',
            '-c:v', 'libx264', '-crf', '18',
            video_path
        ]
        subprocess.run(cmd, capture_output=True)
        print(f"\nVideo: {video_path}")
    except:
        pass

    print(f"Grid: {grid_path}")
    print(f"\nSnappy interpolation complete!")
    print(f"Each texture holds for ~{args.hold_duration*2*args.frames_per_pair/10:.1f}s, then quickly transitions.")


if __name__ == '__main__':
    main()
