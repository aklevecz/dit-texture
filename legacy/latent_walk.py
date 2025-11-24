"""
Random walk through latent space - explore variations of a texture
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


def random_walk(start_noise, num_steps, step_size, device):
    """
    Generate a random walk through noise space.

    Args:
        start_noise: Starting noise tensor
        num_steps: Number of steps in the walk
        step_size: How far to step each time (controls variation)
        device: torch device

    Returns:
        List of noise tensors along the walk
    """
    noise_path = [start_noise]
    current_noise = start_noise.clone()

    for _ in range(num_steps - 1):
        # Generate random direction
        direction = torch.randn_like(current_noise)
        # Normalize direction
        direction = direction / direction.norm()

        # Take a step in that direction
        next_noise = current_noise + step_size * direction

        # Optionally: normalize to keep on unit sphere
        # next_noise = next_noise / next_noise.norm() * start_noise.norm()

        noise_path.append(next_noise)
        current_noise = next_noise

    return noise_path


def smooth_random_walk(start_noise, num_steps, step_size, smoothness, device):
    """
    Smoother random walk using interpolation between random targets.

    Args:
        start_noise: Starting noise
        num_steps: Total number of frames
        step_size: Controls how far targets are from current position
        smoothness: How many frames to interpolate between waypoints (higher = smoother)
        device: torch device
    """
    waypoints = [start_noise]
    current = start_noise.clone()

    # Generate waypoints
    num_waypoints = max(2, num_steps // smoothness)
    for _ in range(num_waypoints - 1):
        # Random direction
        direction = torch.randn_like(current)
        direction = direction / direction.norm()

        # Move in that direction
        target = current + step_size * direction
        waypoints.append(target)
        current = target

    # Interpolate smoothly between waypoints
    noise_path = []
    for i in range(len(waypoints) - 1):
        # How many frames between these waypoints
        frames_in_segment = smoothness if i < len(waypoints) - 2 else (num_steps - len(noise_path))

        for j in range(frames_in_segment):
            t = j / frames_in_segment
            interpolated = slerp(waypoints[i], waypoints[i + 1], t)
            noise_path.append(interpolated)

    # Make sure we have exactly num_steps
    while len(noise_path) < num_steps:
        noise_path.append(waypoints[-1])

    return noise_path[:num_steps]


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Random walk through latent space')
    parser.add_argument('--checkpoint', default='checkpoints/dit_texture_128_checkpoint_1.pt')
    parser.add_argument('--texture', type=str, default='striped')
    parser.add_argument('--steps', type=int, default=200, help='Number of frames')
    parser.add_argument('--step_size', type=float, default=2.0, help='Size of each step (controls variation)')
    parser.add_argument('--smoothness', type=int, default=20, help='Frames between waypoints (higher = smoother)')
    parser.add_argument('--mode', default='smooth', choices=['random', 'smooth'], help='Walk type')
    parser.add_argument('--output', default='latent_walk')
    parser.add_argument('--seed', type=int, default=42)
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
    print("Latent Space Random Walk")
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
    print(f"Mode: {args.mode}")
    print(f"Steps: {args.steps}")
    print(f"Step size: {args.step_size}")
    if args.mode == 'smooth':
        print(f"Smoothness: {args.smoothness} frames/waypoint")

    # Starting point
    torch.manual_seed(args.seed)
    start_noise = torch.randn(1, 3, img_size, img_size, device=device)

    # Generate walk
    print("\nGenerating random walk path...")
    if args.mode == 'smooth':
        noise_path = smooth_random_walk(start_noise, args.steps, args.step_size, args.smoothness, device)
    else:
        noise_path = random_walk(start_noise, args.steps, args.step_size, device)

    # Output
    os.makedirs(args.output, exist_ok=True)
    frames_dir = os.path.join(args.output, 'frames')
    os.makedirs(frames_dir, exist_ok=True)

    print("\nGenerating frames...")
    for i, noise in enumerate(tqdm(noise_path)):
        with torch.no_grad():
            img = ddim_sample(model, diffusion, noise, class_label, device, args.ddim_steps)

        # Save
        sample = (img + 1) / 2
        save_image(sample, os.path.join(frames_dir, f'frame_{i:04d}.png'))

        torch.cuda.empty_cache()

    # Grid
    print("\nCreating grid and video...")
    frame_tensors = []
    for i in range(args.steps):
        frame = Image.open(os.path.join(frames_dir, f'frame_{i:04d}.png'))
        import torchvision.transforms as T
        frame_tensors.append(T.ToTensor()(frame))

    grid_tensor = torch.stack(frame_tensors)
    grid_path = os.path.join(args.output, f'{args.texture}_walk.png')
    save_image(grid_tensor, grid_path, nrow=min(10, args.steps))

    # Video
    try:
        video_path = os.path.join(args.output, f'{args.texture}_walk.mp4')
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
    print("\nRandom walk complete! Exploring variations of the same texture.")


if __name__ == '__main__':
    main()
