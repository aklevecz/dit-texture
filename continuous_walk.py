"""
Continuous noise walk with renormalization to preserve detail
"""

import torch
from torchvision.utils import save_image
from PIL import Image
import os
from tqdm import tqdm
import subprocess
import numpy as np

from dit_texture import DiT_Texture, GaussianDiffusion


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


def continuous_noise_walk(start_noise, num_frames, step_size, device):
    """
    Continuous walk through noise space with soft renormalization

    Args:
        start_noise: Starting noise tensor
        num_frames: Number of frames to generate
        step_size: Size of each step (controls speed of change)
        device: torch device

    Returns:
        List of noise tensors
    """
    noise_path = [start_noise]
    current_noise = start_noise.clone()

    # Start with a random direction
    current_direction = torch.randn_like(current_noise)
    current_direction = current_direction / current_direction.norm()

    for i in range(num_frames - 1):
        # Add some randomness to direction to create smooth but non-linear path
        # Mix current direction with a new random direction
        new_random = torch.randn_like(current_noise)
        new_random = new_random / new_random.norm()

        # Smoothly evolve direction: 70% current direction + 30% new random
        # (more chaotic than before)
        current_direction = 0.7 * current_direction + 0.3 * new_random
        current_direction = current_direction / current_direction.norm()

        # Take step
        current_noise = current_noise + step_size * current_direction

        # Soft renormalization: gently pull towards std=1.0 rather than forcing it
        # This allows more variation while keeping detail reasonable
        current_std = current_noise.std()
        if current_std > 1e-6:
            # Blend between current noise and normalized version
            target_std = 1.0
            alpha = 0.3  # Only 30% correction towards target
            corrected_noise = current_noise * (target_std / current_std)
            current_noise = (1 - alpha) * current_noise + alpha * corrected_noise

        noise_path.append(current_noise.clone())

    return noise_path


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Continuous noise walk with renormalization')
    parser.add_argument('--checkpoint', default='checkpoints/dit_texture_128_checkpoint_1.pt')
    parser.add_argument('--texture', type=str, default='striped')
    parser.add_argument('--frames', type=int, default=200, help='Number of frames')
    parser.add_argument('--step_size', type=float, default=0.3, help='Step size for walk (0.1-1.0)')
    parser.add_argument('--output', default='continuous_walk')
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
    print("Continuous Noise Walk")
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
    print(f"Frames: {args.frames}")
    print(f"Step size: {args.step_size}")

    # Generate starting noise
    torch.manual_seed(args.seed)
    start_noise = torch.randn(1, 3, img_size, img_size, device=device)

    # Generate noise walk
    print("\nGenerating continuous noise walk...")
    noise_path = continuous_noise_walk(start_noise, args.frames, args.step_size, device)

    # Output
    os.makedirs(args.output, exist_ok=True)
    frames_dir = os.path.join(args.output, 'frames')
    os.makedirs(frames_dir, exist_ok=True)

    print("\nGenerating frames from noise walk...")
    for i, noise in enumerate(tqdm(noise_path)):
        with torch.no_grad():
            img = ddim_sample(model, diffusion, noise, class_label, device, args.ddim_steps)

        # Save
        sample = (img + 1) / 2
        save_image(sample, os.path.join(frames_dir, f'frame_{i:04d}.png'))

        torch.cuda.empty_cache()

    # Grid
    print("\nCreating grid and video...")
    sample_indices = list(range(0, args.frames, max(1, args.frames // 20)))
    frame_tensors = []
    for i in sample_indices:
        frame = Image.open(os.path.join(frames_dir, f'frame_{i:04d}.png'))
        import torchvision.transforms as T
        frame_tensors.append(T.ToTensor()(frame))

    grid_tensor = torch.stack(frame_tensors)
    grid_path = os.path.join(args.output, f'{args.texture}_walk_grid.png')
    save_image(grid_tensor, grid_path, nrow=min(5, len(sample_indices)))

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
    print(f"\nContinuous walk complete!")
    print(f"Texture evolves smoothly via continuous movement through noise space.")


if __name__ == '__main__':
    main()
