"""
3D Gaussian Noise Traversal for Texture Animation

This approach generates smooth texture animations by sampling 2D slices
from a 3D Gaussian noise volume, moving through the z-axis over time.

Key advantages:
- Maintains proper Gaussian noise structure (compatible with diffusion model)
- Smooth temporal transitions (adjacent slices are spatially correlated)
- Fast generation (just 3D tensor slicing, no complex algorithms)
- Best of both worlds: Gaussian statistics + smooth evolution
"""

import torch
from torchvision.utils import save_image
from PIL import Image
import os
from tqdm import tqdm
import subprocess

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


def generate_3d_gaussian_volume(img_size, depth, device, seed=42, z_smoothing=2.0):
    """
    Generate a 3D volume of Gaussian noise with spatial smoothing in z-direction

    This creates correlation between adjacent z-slices for smooth temporal transitions
    while maintaining proper Gaussian statistics in each slice.

    Args:
        img_size: Size of 2D slices (height, width)
        depth: Depth of the 3D volume (z-dimension)
        device: torch device
        seed: Random seed
        z_smoothing: Gaussian blur sigma in z-direction (higher = smoother transitions)

    Returns:
        3D tensor of shape (3, depth, img_size, img_size)
    """
    torch.manual_seed(seed)
    # Generate independent 3D Gaussian noise: (channels, depth, height, width)
    volume = torch.randn(3, depth, img_size, img_size, device=device)

    # Apply Gaussian blur along z-axis to create temporal correlation
    # Use 1D Gaussian kernel along z-dimension
    if z_smoothing > 0:
        from torch.nn import functional as F

        # Create 1D Gaussian kernel
        kernel_size = int(z_smoothing * 3) * 2 + 1  # 3-sigma rule
        x = torch.arange(kernel_size, device=device, dtype=torch.float32) - kernel_size // 2
        kernel = torch.exp(-0.5 * (x / z_smoothing) ** 2)
        kernel = kernel / kernel.sum()

        # Reshape for conv: (out_channels, in_channels, kernel_d, kernel_h, kernel_w)
        # We want 1D conv along z, so kernel_h=1, kernel_w=1
        kernel = kernel.view(1, 1, -1, 1, 1)

        # Apply to each channel separately
        smoothed_volume = []
        for c in range(3):
            channel_vol = volume[c:c+1].unsqueeze(0)  # (1, 1, D, H, W)
            # Pad in z-dimension to maintain size
            pad_z = kernel_size // 2
            channel_vol_padded = F.pad(channel_vol, (0, 0, 0, 0, pad_z, pad_z), mode='replicate')
            # Apply 3D convolution (but kernel is 1D in z)
            smoothed = F.conv3d(channel_vol_padded, kernel, padding=0)
            smoothed_volume.append(smoothed.squeeze(0))

        volume = torch.cat(smoothed_volume, dim=0)

    return volume


def interpolate_frames_list(frames, interp_steps):
    """
    Interpolate between frames in a list

    Args:
        frames: List of frame tensors (B, C, H, W)
        interp_steps: Number of intermediate frames between each pair

    Returns:
        List of interpolated frames
    """
    if interp_steps <= 0:
        return frames

    interpolated = []

    for i in range(len(frames) - 1):
        frame1 = frames[i]
        frame2 = frames[i + 1]

        # Add the first frame
        interpolated.append(frame1)

        # Add intermediate frames
        for step in range(1, interp_steps + 1):
            alpha = step / (interp_steps + 1)
            interp_frame = (1 - alpha) * frame1 + alpha * frame2
            interpolated.append(interp_frame)

    # Add the last frame
    interpolated.append(frames[-1])

    return interpolated


def extract_slices(volume, num_frames, start_z=0, end_z=None):
    """
    Extract discrete slices from 3D Gaussian volume (no interpolation)

    Args:
        volume: 3D noise volume (C, D, H, W)
        num_frames: Number of frames to generate
        start_z: Starting z index
        end_z: Ending z index (defaults to depth-1)

    Returns:
        List of 2D noise slices
    """
    C, D, H, W = volume.shape
    if end_z is None:
        end_z = D - 1

    # Generate integer z indices
    z_indices = torch.linspace(start_z, end_z, num_frames).long()

    slices = []
    for z in tqdm(z_indices, desc="Extracting slices"):
        # Extract discrete slice (no interpolation)
        slice_2d = volume[:, z, :, :]

        # Renormalize to std=1.0 (z-smoothing reduces variance)
        slice_mean = slice_2d.mean()
        slice_std = slice_2d.std()
        if slice_std > 1e-6:
            slice_2d = (slice_2d - slice_mean) / slice_std

        # Add batch dimension
        slice_2d = slice_2d.unsqueeze(0)  # (1, C, H, W)
        slices.append(slice_2d)

    return slices


def main():
    import argparse

    parser = argparse.ArgumentParser(description='3D Gaussian Noise Walk')
    parser.add_argument('--checkpoint', default='checkpoints/dit_texture_128_checkpoint_1.pt')
    parser.add_argument('--texture', type=str, default='striped')
    parser.add_argument('--frames', type=int, default=200, help='Number of frames')
    parser.add_argument('--depth', type=int, default=500, help='Depth of 3D volume (should be >= z_range)')
    parser.add_argument('--z_range', type=int, default=None, help='How far to traverse in z (default: depth-1). Use small values like 10-50 for subtle mutations')
    parser.add_argument('--output', default='gaussian_3d_walk')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--ddim_steps', type=int, default=100)
    parser.add_argument('--interp_steps', type=int, default=0, help='Number of interpolated frames between each pair (0=no interpolation)')
    parser.add_argument('--fps', type=int, default=30, help='Output video framerate')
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
    print("3D Gaussian Noise Walk")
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
    print(f"3D Volume Depth: {args.depth}")

    # Determine z range
    z_range = args.z_range if args.z_range is not None else args.depth - 1
    z_step = z_range / args.frames if args.frames > 1 else 0
    print(f"Z-axis travel range: 0 to {z_range} (step size: {z_step:.3f} per frame)")

    # Generate 3D Gaussian volume
    print("\nGenerating 3D Gaussian noise volume...")
    volume = generate_3d_gaussian_volume(img_size, args.depth, device, args.seed)
    print(f"Volume shape: {volume.shape}")

    # Extract discrete slices
    print("\nExtracting slices...")
    noise_sequence = extract_slices(volume, args.frames, start_z=0, end_z=z_range)

    # Output
    os.makedirs(args.output, exist_ok=True)
    frames_dir = os.path.join(args.output, 'frames')
    os.makedirs(frames_dir, exist_ok=True)

    print("\nGenerating frames from 3D Gaussian noise...")
    generated_frames = []
    for i, noise in enumerate(tqdm(noise_sequence)):
        with torch.no_grad():
            img = ddim_sample(model, diffusion, noise, class_label, device, args.ddim_steps)

        # Normalize to [0, 1]
        sample = (img + 1) / 2
        generated_frames.append(sample)

        torch.cuda.empty_cache()

    # Frame interpolation
    if args.interp_steps > 0:
        print(f"\nInterpolating frames ({args.interp_steps} steps between each pair)...")
        generated_frames = interpolate_frames_list(generated_frames, args.interp_steps)
        print(f"Total frames after interpolation: {len(generated_frames)}")

    # Save frames
    print("\nSaving frames...")
    for i, sample in enumerate(tqdm(generated_frames)):
        save_image(sample, os.path.join(frames_dir, f'frame_{i:04d}.png'))

    # Grid
    print("\nCreating grid and video...")
    sample_indices = list(range(0, args.frames, max(1, args.frames // 20)))
    frame_tensors = []
    for i in sample_indices:
        frame = Image.open(os.path.join(frames_dir, f'frame_{i:04d}.png'))
        import torchvision.transforms as T
        frame_tensors.append(T.ToTensor()(frame))

    grid_tensor = torch.stack(frame_tensors)
    grid_path = os.path.join(args.output, f'{args.texture}_gaussian3d_grid.png')
    save_image(grid_tensor, grid_path, nrow=min(5, len(sample_indices)))

    # Video
    try:
        video_path = os.path.join(args.output, f'{args.texture}_gaussian3d.mp4')
        cmd = [
            'ffmpeg', '-y', '-framerate', str(args.fps),
            '-i', os.path.join(frames_dir, 'frame_%04d.png'),
            '-vf', f'fps={args.fps},format=yuv420p',
            '-c:v', 'libx264', '-crf', '18',
            video_path
        ]
        subprocess.run(cmd, capture_output=True)
        print(f"\nVideo: {video_path}")
    except:
        pass

    print(f"Grid: {grid_path}")
    print(f"\n3D Gaussian noise walk complete!")
    print(f"Traversed from z=0 to z={z_range} (step size: {z_step:.3f})")


if __name__ == '__main__':
    main()
