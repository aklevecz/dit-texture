"""
Generate morphing sequences by interpolating through latent space

Creates smooth transitions between textures by interpolating the initial
noise vectors and generating frames at each interpolation step.
"""

import torch
import numpy as np
from PIL import Image
import argparse
from pathlib import Path
from tqdm import tqdm
from torchvision.utils import save_image

from dit_texture_rope import DiT_Texture_RoPE, GaussianDiffusion


def spherical_interpolation(v1, v2, t):
    """
    Spherical linear interpolation (slerp) between two vectors
    Better than linear interpolation for high-dimensional spaces
    """
    # Normalize vectors
    v1_norm = v1 / torch.norm(v1)
    v2_norm = v2 / torch.norm(v2)

    # Compute angle between vectors
    dot = torch.sum(v1_norm * v2_norm)
    dot = torch.clamp(dot, -1.0, 1.0)
    theta = torch.acos(dot)

    # Slerp formula
    if theta < 0.001:
        # Vectors are very close, use linear interpolation
        return (1 - t) * v1 + t * v2

    sin_theta = torch.sin(theta)
    return (torch.sin((1 - t) * theta) / sin_theta) * v1 + (torch.sin(t * theta) / sin_theta) * v2


def linear_interpolation(v1, v2, t):
    """Simple linear interpolation"""
    return (1 - t) * v1 + t * v2


def generate_morph_sequence(
    model_path,
    output_dir,
    texture_class=0,
    num_frames=30,
    seed_start=42,
    seed_end=123,
    image_size=256,
    interpolation='slerp',
    cfg_scale=1.0,
    num_steps=50,
    save_as_grid=True
):
    """
    Generate a morphing sequence between two latent noise vectors

    Args:
        model_path: Path to DiT checkpoint
        output_dir: Directory to save frames
        texture_class: Texture class index
        num_frames: Number of frames in morph sequence
        seed_start: Random seed for start image
        seed_end: Random seed for end image
        image_size: Output image size
        interpolation: 'slerp' or 'linear'
        cfg_scale: Classifier-free guidance scale
        num_steps: Number of diffusion steps
        save_as_grid: Save all frames as a grid
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)

    # Load model
    print(f"Loading model from {model_path}")
    model = DiT_models['DiT-S/2'](
        input_size=image_size,
        num_classes=47
    ).to(device)

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    print("Model loaded!")

    # Setup scheduler
    scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        beta_schedule='linear'
    )
    scheduler.set_timesteps(num_steps)

    # Class conditioning
    class_labels = torch.tensor([texture_class], device=device)

    print(f"\nGenerating {num_frames} frames morphing from seed {seed_start} to {seed_end}")
    print(f"Interpolation: {interpolation}")
    print(f"Class: {texture_class}, CFG scale: {cfg_scale}, Steps: {num_steps}\n")

    # Generate initial noise vectors for start and end
    latent_shape = (1, 4, image_size // 8, image_size // 8)

    # Start noise
    torch.manual_seed(seed_start)
    noise_start = torch.randn(latent_shape, device=device)

    # End noise
    torch.manual_seed(seed_end)
    noise_end = torch.randn(latent_shape, device=device)

    # Choose interpolation function
    interp_fn = spherical_interpolation if interpolation == 'slerp' else linear_interpolation

    frames = []

    # Generate frames
    for frame_idx in tqdm(range(num_frames), desc="Generating frames"):
        # Interpolation parameter
        t = frame_idx / (num_frames - 1)

        # Interpolate noise
        noise_t = interp_fn(noise_start, noise_end, t)

        # Denoise to generate image
        latents = noise_t.clone()

        with torch.no_grad():
            for timestep in scheduler.timesteps:
                # Classifier-free guidance
                if cfg_scale > 1.0:
                    # Conditional prediction
                    noise_pred_cond = model(
                        latents,
                        timestep.unsqueeze(0).to(device),
                        class_labels
                    )

                    # Unconditional prediction (null class)
                    noise_pred_uncond = model(
                        latents,
                        timestep.unsqueeze(0).to(device),
                        torch.tensor([47], device=device)  # Assuming 47 is null class
                    )

                    # CFG
                    noise_pred = noise_pred_uncond + cfg_scale * (noise_pred_cond - noise_pred_uncond)
                else:
                    noise_pred = model(latents, timestep.unsqueeze(0).to(device), class_labels)

                # Scheduler step
                latents = scheduler.step(noise_pred, timestep, latents).prev_sample

        # Decode latents to image
        image = latents.squeeze(0).permute(1, 2, 0).cpu().numpy()
        image = ((image + 1) * 127.5).clip(0, 255).astype(np.uint8)

        # Handle grayscale vs RGB
        if image.shape[-1] == 1:
            image = image.squeeze(-1)
        elif image.shape[-1] == 4:
            image = image[:, :, :3]

        pil_image = Image.fromarray(image)
        frames.append(pil_image)

        # Save individual frame
        frame_path = output_path / f"frame_{frame_idx:04d}.png"
        pil_image.save(frame_path)

    print(f"\nSaved {len(frames)} frames to {output_path}")

    # Create grid visualization
    if save_as_grid and len(frames) > 0:
        # Calculate grid dimensions
        cols = min(10, num_frames)
        rows = (num_frames + cols - 1) // cols

        # Create grid
        grid_w = cols * image_size
        grid_h = rows * image_size
        grid = Image.new('RGB', (grid_w, grid_h))

        for idx, frame in enumerate(frames):
            row = idx // cols
            col = idx % cols
            grid.paste(frame, (col * image_size, row * image_size))

        grid_path = output_path / "morph_grid.png"
        grid.save(grid_path)
        print(f"Saved grid visualization: {grid_path}")

    print("\nDone!")


def main():
    parser = argparse.ArgumentParser(description='Generate texture morph sequences')
    parser.add_argument('--model', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--output', type=str, default='morph_output', help='Output directory')
    parser.add_argument('--class', dest='texture_class', type=int, default=0,
                        help='Texture class index')
    parser.add_argument('--frames', type=int, default=30, help='Number of frames')
    parser.add_argument('--seed-start', type=int, default=42, help='Start seed')
    parser.add_argument('--seed-end', type=int, default=123, help='End seed')
    parser.add_argument('--size', type=int, default=256, help='Image size')
    parser.add_argument('--interpolation', type=str, default='slerp',
                        choices=['slerp', 'linear'], help='Interpolation method')
    parser.add_argument('--cfg', type=float, default=1.0, help='CFG scale')
    parser.add_argument('--steps', type=int, default=50, help='Diffusion steps')
    parser.add_argument('--no-grid', action='store_true', help='Skip grid visualization')

    args = parser.parse_args()

    generate_morph_sequence(
        args.model,
        args.output,
        args.texture_class,
        args.frames,
        args.seed_start,
        args.seed_end,
        args.size,
        args.interpolation,
        args.cfg,
        args.steps,
        not args.no_grid
    )


if __name__ == '__main__':
    main()
