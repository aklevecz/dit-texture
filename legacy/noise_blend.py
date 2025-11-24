"""
Blend multiple noise samples together for chaotic/evolving textures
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


def generate_evolving_blend(noise_pool, num_frames, device):
    """
    Generate noise by blending from a pool, with weights that evolve over time

    Args:
        noise_pool: List of noise tensors
        num_frames: Number of frames to generate
        device: torch device

    Returns:
        List of blended noise tensors
    """
    num_noises = len(noise_pool)
    blended_noises = []

    for frame_idx in range(num_frames):
        # Each frame has different blend weights
        # Use sine waves with high power to create sharper transitions
        weights = []
        for i in range(num_noises):
            # Different phase and frequency for each noise source
            phase = (i / num_noises) * 2 * np.pi
            freq = 0.5 + (i * 0.3)  # Vary frequency
            # Higher power (6 instead of 2) makes one source dominate at a time
            w = np.sin(2 * np.pi * freq * (frame_idx / num_frames) + phase) ** 6
            weights.append(w)

        # Normalize weights
        weights = np.array(weights)
        weights = weights / weights.sum()

        # Blend noises
        blended = sum(w * noise for w, noise in zip(weights, noise_pool))

        # Renormalize to preserve noise magnitude and detail
        # Target std of ~1.0 (standard normal distribution)
        current_std = blended.std()
        if current_std > 1e-6:  # Avoid division by zero
            blended = blended * (1.0 / current_std)

        blended_noises.append(blended)

    return blended_noises


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Blend multiple noise sources for evolving textures')
    parser.add_argument('--checkpoint', default='checkpoints/dit_texture_128_checkpoint_1.pt')
    parser.add_argument('--texture', type=str, default='striped')
    parser.add_argument('--num_noise_sources', type=int, default=5, help='Number of noise sources to blend')
    parser.add_argument('--frames', type=int, default=200, help='Total frames')
    parser.add_argument('--output', default='noise_blend')
    parser.add_argument('--seed_start', type=int, default=0)
    parser.add_argument('--seed_step', type=int, default=2000)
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
    print("Noise Blending - Evolving Multi-Source Mix")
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
    print(f"Noise sources: {args.num_noise_sources}")
    print(f"Frames: {args.frames}")

    # Generate noise pool
    print("\nGenerating noise pool...")
    noise_pool = []
    for i in range(args.num_noise_sources):
        seed = args.seed_start + (i * args.seed_step)
        torch.manual_seed(seed)
        noise = torch.randn(1, 3, img_size, img_size, device=device)
        noise_pool.append(noise)

    # Generate blended noises
    print("Creating blended noise sequence...")
    blended_noises = generate_evolving_blend(noise_pool, args.frames, device)

    # Output
    os.makedirs(args.output, exist_ok=True)
    frames_dir = os.path.join(args.output, 'frames')
    os.makedirs(frames_dir, exist_ok=True)

    print("\nGenerating frames from blended noise...")
    for i, noise in enumerate(tqdm(blended_noises)):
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
    grid_path = os.path.join(args.output, f'{args.texture}_blend_grid.png')
    save_image(grid_tensor, grid_path, nrow=min(5, len(sample_indices)))

    # Video
    try:
        video_path = os.path.join(args.output, f'{args.texture}_blend.mp4')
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
    print(f"\nBlended noise animation complete!")
    print("Weights evolve smoothly - different noise sources fade in/out over time.")


if __name__ == '__main__':
    main()
