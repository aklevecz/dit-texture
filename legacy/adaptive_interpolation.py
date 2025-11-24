"""
Adaptive interpolation - more steps around the transition, fewer at endpoints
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
    """DDIM sampling - standard, no hacks"""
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


def generate_adaptive_t_values(total_steps, dense_region_center=0.5, dense_region_width=0.2, density_ratio=3.0):
    """
    Generate t values with higher density around the transition point.

    Args:
        total_steps: Total number of frames to generate
        dense_region_center: Where to concentrate samples (0.5 = middle)
        dense_region_width: Width of dense region (0.2 = 20% of total range)
        density_ratio: How much denser the middle should be compared to ends
    """
    t_values = []

    # Define the dense region boundaries
    dense_start = dense_region_center - dense_region_width / 2
    dense_end = dense_region_center + dense_region_width / 2

    # Allocate steps proportionally
    # If density_ratio=3, middle gets 3x more samples per unit length
    sparse_length = 1.0 - dense_region_width  # Total length of sparse regions
    dense_length = dense_region_width

    # Total "weighted" length
    weighted_total = sparse_length + (dense_length * density_ratio)

    # Calculate how many steps go in each region
    steps_in_dense = int(total_steps * (dense_length * density_ratio) / weighted_total)
    steps_in_sparse = total_steps - steps_in_dense

    # Split sparse steps between start and end
    steps_before = int(steps_in_sparse * dense_start / sparse_length)
    steps_after = steps_in_sparse - steps_before

    # Generate evenly spaced points in each region
    if steps_before > 0:
        t_values.extend(np.linspace(0.0, dense_start, steps_before, endpoint=False).tolist())

    if steps_in_dense > 0:
        t_values.extend(np.linspace(dense_start, dense_end, steps_in_dense, endpoint=False).tolist())

    if steps_after > 0:
        t_values.extend(np.linspace(dense_end, 1.0, steps_after + 1).tolist())
    else:
        t_values.append(1.0)

    return sorted(t_values)


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Adaptive interpolation with dense sampling around transition')
    parser.add_argument('--checkpoint', default='checkpoints/dit_texture_128_checkpoint_1.pt')
    parser.add_argument('--texture1', type=str, default='striped')
    parser.add_argument('--texture2', type=str, default='dotted')
    parser.add_argument('--steps', type=int, default=200, help='Total number of frames')
    parser.add_argument('--dense_width', type=float, default=0.2, help='Width of dense region (0-1)')
    parser.add_argument('--density_ratio', type=float, default=3.0, help='How much denser middle should be')
    parser.add_argument('--output', default='adaptive_interpolation')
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
    print("Adaptive Interpolation (Dense sampling around transition)")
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

    # Classes
    class1_idx = TEXTURE_CATEGORIES.index(args.texture1)
    class2_idx = TEXTURE_CATEGORIES.index(args.texture2)

    print(f"\n{args.texture1} -> {args.texture2}")
    print(f"Total steps: {args.steps}")
    print(f"Dense region width: {args.dense_width*100:.0f}% of range")
    print(f"Density ratio: {args.density_ratio}x")

    # Generate adaptive t values
    t_values = generate_adaptive_t_values(
        args.steps,
        dense_region_center=0.5,
        dense_region_width=args.dense_width,
        density_ratio=args.density_ratio
    )

    print(f"\nSampling distribution:")
    print(f"  Before transition: {sum(1 for t in t_values if t < 0.4)} frames")
    print(f"  Around transition (0.4-0.6): {sum(1 for t in t_values if 0.4 <= t <= 0.6)} frames")
    print(f"  After transition: {sum(1 for t in t_values if t > 0.6)} frames")

    # Noises
    torch.manual_seed(args.seed1)
    noise1 = torch.randn(1, 3, img_size, img_size, device=device)
    torch.manual_seed(args.seed2)
    noise2 = torch.randn(1, 3, img_size, img_size, device=device)

    # Output
    os.makedirs(args.output, exist_ok=True)
    frames_dir = os.path.join(args.output, 'frames')
    os.makedirs(frames_dir, exist_ok=True)

    print("\nGenerating frames...")
    print("Method: Slerp noise, switch class at midpoint, adaptive sampling")

    for idx, t in enumerate(tqdm(t_values)):
        # Interpolate noise with slerp
        interp_noise = slerp(noise1, noise2, t)

        # Switch class at midpoint
        class_idx = class1_idx if t < 0.5 else class2_idx
        class_label = torch.tensor([class_idx], device=device)

        # Generate
        with torch.no_grad():
            img = ddim_sample(model, diffusion, interp_noise, class_label, device, args.ddim_steps)

        # Save
        sample = (img + 1) / 2
        save_image(sample, os.path.join(frames_dir, f'frame_{idx:04d}.png'))

        torch.cuda.empty_cache()

    # Grid
    print("\nCreating grid and video...")
    frame_tensors = []
    for i in range(len(t_values)):
        frame = Image.open(os.path.join(frames_dir, f'frame_{i:04d}.png'))
        import torchvision.transforms as T
        frame_tensors.append(T.ToTensor()(frame))

    grid_tensor = torch.stack(frame_tensors)
    grid_path = os.path.join(args.output, f'{args.texture1}_to_{args.texture2}.png')
    save_image(grid_tensor, grid_path, nrow=min(10, len(t_values)))

    # Video
    try:
        video_path = os.path.join(args.output, f'{args.texture1}_to_{args.texture2}.mp4')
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
    print("\nAdaptive sampling concentrates frames around the transition!")


if __name__ == '__main__':
    main()
