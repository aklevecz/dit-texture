"""
3D Simplex Noise Traversal for Texture Animation

This approach generates smooth texture animations by sampling 2D slices
from a 3D simplex noise field, moving through the z-axis over time.

Key advantages:
- Smoothness guaranteed by mathematical properties of simplex noise
- No manual blending needed - continuity is inherent
- Step size controls evolution speed
- More natural than discrete random samples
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


class SimplexNoise3D:
    """
    3D Simplex noise generator
    Based on opensimplex-like algorithm but simplified for our use case
    """
    def __init__(self, seed=0):
        np.random.seed(seed)
        # Permutation table for randomness
        self.perm = np.arange(256, dtype=np.int32)
        np.random.shuffle(self.perm)
        self.perm = np.concatenate([self.perm, self.perm])  # Double for wrapping

    def noise(self, x, y, z):
        """
        Generate 3D simplex noise value at (x, y, z)
        Returns value in range roughly [-1, 1]
        Supports vectorized input (arrays)
        """
        # Simplified 3D simplex noise using gradient noise approach
        # For production, consider using opensimplex library

        # Integer coordinates
        X = np.floor(x).astype(np.int32) & 255
        Y = np.floor(y).astype(np.int32) & 255
        Z = np.floor(z).astype(np.int32) & 255

        # Fractional coordinates
        x = x - np.floor(x)
        y = y - np.floor(y)
        z = z - np.floor(z)

        # Fade curves
        u = self._fade(x)
        v = self._fade(y)
        w = self._fade(z)

        # Hash coordinates of cube corners
        A = self.perm[X] + Y
        AA = self.perm[A] + Z
        AB = self.perm[A + 1] + Z
        B = self.perm[X + 1] + Y
        BA = self.perm[B] + Z
        BB = self.perm[B + 1] + Z

        # Blend results from 8 corners of cube
        return self._lerp(w,
            self._lerp(v,
                self._lerp(u, self._grad(self.perm[AA], x, y, z),
                             self._grad(self.perm[BA], x-1, y, z)),
                self._lerp(u, self._grad(self.perm[AB], x, y-1, z),
                             self._grad(self.perm[BB], x-1, y-1, z))),
            self._lerp(v,
                self._lerp(u, self._grad(self.perm[AA+1], x, y, z-1),
                             self._grad(self.perm[BA+1], x-1, y, z-1)),
                self._lerp(u, self._grad(self.perm[AB+1], x, y-1, z-1),
                             self._grad(self.perm[BB+1], x-1, y-1, z-1))))

    def _fade(self, t):
        """Fade function: 6t^5 - 15t^4 + 10t^3"""
        return t * t * t * (t * (t * 6 - 15) + 10)

    def _lerp(self, t, a, b):
        """Linear interpolation"""
        return a + t * (b - a)

    def _grad(self, hash_val, x, y, z):
        """Gradient function - vectorized"""
        h = hash_val & 15
        u = np.where(h < 8, x, y)
        v = np.where(h < 4, y, np.where((h == 12) | (h == 14), x, z))
        return np.where((h & 1) == 0, u, -u) + np.where((h & 2) == 0, v, -v)


def generate_3d_noise_sequence(img_size, num_frames, z_start, z_step, scale, seed, device):
    """
    Generate sequence of noise tensors by traversing 3D simplex noise

    Args:
        img_size: Size of noise tensor (assumes square)
        num_frames: Number of frames to generate
        z_start: Starting z coordinate
        z_step: How far to move in z per frame
        scale: Spatial scale of noise (smaller = more detailed)
        seed: Random seed for noise generation
        device: torch device

    Returns:
        List of noise tensors
    """
    noise_gen = SimplexNoise3D(seed=seed)
    noise_sequence = []

    print(f"Generating 3D simplex noise sequence (VECTORIZED)...")
    print(f"  Scale: {scale}, Z-step: {z_step}")

    # Pre-compute coordinate grids (vectorized!)
    y_coords, x_coords = np.meshgrid(
        np.arange(img_size) / scale,
        np.arange(img_size) / scale,
        indexing='ij'
    )
    x_coords = x_coords.flatten()
    y_coords = y_coords.flatten()

    for frame_idx in tqdm(range(num_frames), desc="Generating noise"):
        z = z_start + frame_idx * z_step

        # Generate noise for each channel
        noise_tensor = torch.zeros(1, 3, img_size, img_size, device=device)

        for c in range(3):
            # Offset z slightly per channel for color variation
            z_c = z + c * 0.7

            # Create z array
            z_coords = np.full_like(x_coords, z_c)

            # Vectorized noise computation for all pixels at once (TRUE VECTORIZATION!)
            noise_vals = noise_gen.noise(x_coords, y_coords, z_coords)

            # Reshape back to 2D
            noise_vals = noise_vals.reshape(img_size, img_size)
            noise_tensor[0, c] = torch.from_numpy(noise_vals).float()

        # Normalize to mean=0, std=1.0 (match Gaussian noise distribution)
        noise_mean = noise_tensor.mean()
        noise_std = noise_tensor.std()
        if noise_std > 1e-6:
            noise_tensor = (noise_tensor - noise_mean) / noise_std

        noise_sequence.append(noise_tensor.to(device))

    return noise_sequence


def main():
    import argparse

    parser = argparse.ArgumentParser(description='3D Simplex Noise Traversal')
    parser.add_argument('--checkpoint', default='checkpoints/dit_texture_128_checkpoint_1.pt')
    parser.add_argument('--texture', type=str, default='striped')
    parser.add_argument('--frames', type=int, default=200, help='Number of frames')
    parser.add_argument('--z_step', type=float, default=0.05, help='Z-axis step size (controls speed)')
    parser.add_argument('--z_start', type=float, default=0.0, help='Starting z coordinate')
    parser.add_argument('--scale', type=float, default=10.0, help='Spatial scale (lower = more detail)')
    parser.add_argument('--output', default='simplex_walk')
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
    print("3D Simplex Noise Traversal")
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
    print(f"Z-step: {args.z_step}")
    print(f"Scale: {args.scale}")

    # Generate 3D noise sequence
    noise_sequence = generate_3d_noise_sequence(
        img_size=img_size,
        num_frames=args.frames,
        z_start=args.z_start,
        z_step=args.z_step,
        scale=args.scale,
        seed=args.seed,
        device=device
    )

    # Output
    os.makedirs(args.output, exist_ok=True)
    frames_dir = os.path.join(args.output, 'frames')
    os.makedirs(frames_dir, exist_ok=True)

    print("\nGenerating frames from 3D noise...")
    for i, noise in enumerate(tqdm(noise_sequence)):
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
    grid_path = os.path.join(args.output, f'{args.texture}_simplex_grid.png')
    save_image(grid_tensor, grid_path, nrow=min(5, len(sample_indices)))

    # Video
    try:
        video_path = os.path.join(args.output, f'{args.texture}_simplex.mp4')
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
    print(f"\n3D Simplex noise walk complete!")
    print(f"Traversed z from {args.z_start} to {args.z_start + args.frames * args.z_step}")


if __name__ == '__main__':
    main()
