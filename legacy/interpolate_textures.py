"""
Interpolate between textures in latent space

Creates smooth transitions/morphs between different textures
"""

import torch
from torchvision.utils import save_image
from PIL import Image
import os
from tqdm import tqdm
import numpy as np

from dit_texture import DiT_Texture, GaussianDiffusion


def ddim_sample_from_noise(model, diffusion, noise, class_labels, device, ddim_steps=100):
    """
    Generate image from specific noise (for interpolation)

    Args:
        noise: Starting noise tensor [batch, 3, H, W]
        class_labels: Class conditioning
    """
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
    """
    Spherical linear interpolation
    Better than linear interpolation for high-dimensional spaces

    Args:
        v0, v1: Tensors to interpolate between
        t: Interpolation parameter [0, 1]
    """
    v0 = v0.flatten()
    v1 = v1.flatten()

    # Normalize
    v0_norm = v0 / (v0.norm() + 1e-8)
    v1_norm = v1 / (v1.norm() + 1e-8)

    # Dot product
    dot = (v0_norm * v1_norm).sum()
    dot = torch.clamp(dot, -1.0, 1.0)

    # Angle between vectors
    theta = torch.acos(dot)

    # Interpolate
    if theta.abs() < 1e-3:
        # Vectors are very close, use linear interpolation
        result = (1 - t) * v0 + t * v1
    else:
        result = (torch.sin((1 - t) * theta) / torch.sin(theta)) * v0 + \
                 (torch.sin(t * theta) / torch.sin(theta)) * v1

    return result.reshape(v0.shape if len(v0.shape) > 1 else v1.shape)


def interpolate_noise(noise1, noise2, steps=10, method='slerp'):
    """
    Interpolate between two noise tensors

    Args:
        noise1, noise2: Noise tensors
        steps: Number of interpolation steps
        method: 'linear' or 'slerp'

    Returns:
        List of interpolated noise tensors
    """
    original_shape = noise1.shape
    interpolated = []

    for i in range(steps):
        t = i / (steps - 1)  # 0 to 1

        if method == 'slerp':
            interp_noise = slerp(noise1, noise2, t)
            interp_noise = interp_noise.reshape(original_shape)
        else:  # linear
            interp_noise = (1 - t) * noise1 + t * noise2

        interpolated.append(interp_noise)

    return interpolated


def interpolate_class_embeddings(class1, class2, steps=10):
    """Interpolate between class labels"""
    interpolated = []
    for i in range(steps):
        t = i / (steps - 1)
        # For class interpolation, we'll alternate or blend
        # Simple approach: use class1 for first half, class2 for second half
        if i < steps // 2:
            interpolated.append(class1)
        else:
            interpolated.append(class2)
    return interpolated


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Interpolate between textures')
    parser.add_argument('--checkpoint', default='checkpoints/dit_texture_128_checkpoint_1.pt')
    parser.add_argument('--texture1', type=str, default='striped', help='First texture type')
    parser.add_argument('--texture2', type=str, default='dotted', help='Second texture type')
    parser.add_argument('--steps', type=int, default=10, help='Number of interpolation steps')
    parser.add_argument('--method', default='slerp', choices=['linear', 'slerp'], help='Interpolation method')
    parser.add_argument('--output', default='interpolation_results', help='Output directory')
    parser.add_argument('--seed1', type=int, default=42, help='Random seed for first texture')
    parser.add_argument('--seed2', type=int, default=123, help='Random seed for second texture')
    parser.add_argument('--ddim_steps', type=int, default=100, help='DDIM sampling steps')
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
    print("Texture Interpolation")
    print("="*60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load model
    print(f"\nLoading checkpoint: {args.checkpoint}")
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
    print("Model loaded!")

    # Setup diffusion
    diffusion = GaussianDiffusion(timesteps=1000, beta_schedule='cosine')
    diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)

    # Get class indices
    class1_idx = TEXTURE_CATEGORIES.index(args.texture1) if args.texture1 in TEXTURE_CATEGORIES else 0
    class2_idx = TEXTURE_CATEGORIES.index(args.texture2) if args.texture2 in TEXTURE_CATEGORIES else 1

    print(f"\nInterpolating:")
    print(f"  {args.texture1} (class {class1_idx}) -> {args.texture2} (class {class2_idx})")
    print(f"  Steps: {args.steps}")
    print(f"  Method: {args.method}")

    # Create output directory
    os.makedirs(args.output, exist_ok=True)

    # Generate two different starting noises
    torch.manual_seed(args.seed1)
    noise1 = torch.randn(1, 3, img_size, img_size, device=device)

    torch.manual_seed(args.seed2)
    noise2 = torch.randn(1, 3, img_size, img_size, device=device)

    # Interpolate noise
    print("\nInterpolating in noise space...")
    interpolated_noises = interpolate_noise(noise1, noise2, args.steps, args.method)

    # Generate images
    print("Generating interpolated textures...")

    # Get class embeddings for smooth interpolation
    with torch.no_grad():
        class1_emb = model.y_embedder(torch.tensor([class1_idx], device=device))
        class2_emb = model.y_embedder(torch.tensor([class2_idx], device=device))

    results = []

    for i, noise in enumerate(tqdm(interpolated_noises)):
        # Smoothly interpolate class embeddings
        t = i / (args.steps - 1)

        # Interpolate the class embedding
        if args.method == 'slerp':
            interp_class_emb = slerp(class1_emb, class2_emb, t)
        else:
            interp_class_emb = (1 - t) * class1_emb + t * class2_emb

        # Temporarily replace y_embedder output
        original_forward = model.y_embedder.forward

        def custom_forward(labels):
            return interp_class_emb

        model.y_embedder.forward = custom_forward

        with torch.no_grad():
            sample = ddim_sample_from_noise(
                model, diffusion,
                noise.unsqueeze(0) if noise.dim() == 3 else noise,
                torch.tensor([0], device=device),  # Dummy label, we're overriding embedding
                device,
                ddim_steps=args.ddim_steps
            )

        # Restore original forward
        model.y_embedder.forward = original_forward

        results.append(sample)

    # Save individual frames
    print("\nSaving results...")
    frames_dir = os.path.join(args.output, 'frames')
    os.makedirs(frames_dir, exist_ok=True)

    for i, sample in enumerate(results):
        sample = (sample + 1) / 2
        frame_path = os.path.join(frames_dir, f'frame_{i:03d}.png')
        save_image(sample, frame_path)

    # Save as grid
    all_samples = torch.cat(results, dim=0)
    all_samples = (all_samples + 1) / 2
    grid_path = os.path.join(args.output, f'{args.texture1}_to_{args.texture2}_grid.png')
    save_image(all_samples, grid_path, nrow=args.steps)

    # Save as sequence
    sequence_path = os.path.join(args.output, f'{args.texture1}_to_{args.texture2}_sequence.png')
    save_image(all_samples, sequence_path, nrow=1)

    # Create MP4 video
    print("\nCreating MP4 video...")
    try:
        import subprocess

        video_path = os.path.join(args.output, f'{args.texture1}_to_{args.texture2}.mp4')

        # Use ffmpeg to create video
        # Loop forward and backward for smooth loop
        cmd = [
            'ffmpeg',
            '-y',  # Overwrite output file
            '-framerate', '10',  # 10 fps
            '-i', os.path.join(frames_dir, 'frame_%03d.png'),
            '-vf', 'fps=10,format=yuv420p',  # Compatibility
            '-c:v', 'libx264',
            '-crf', '18',  # High quality
            video_path
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode == 0:
            print(f"Video created: {video_path}")

            # Also create a looping version (forward then backward)
            loop_video_path = os.path.join(args.output, f'{args.texture1}_to_{args.texture2}_loop.mp4')

            # Create reverse frames list
            import tempfile
            with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
                # Forward
                for i in range(args.steps):
                    f.write(f"file 'frames/frame_{i:03d}.png'\n")
                # Backward (skip first and last to avoid duplicate)
                for i in range(args.steps - 2, 0, -1):
                    f.write(f"file 'frames/frame_{i:03d}.png'\n")
                concat_file = f.name

            cmd_loop = [
                'ffmpeg',
                '-y',
                '-f', 'concat',
                '-safe', '0',
                '-i', concat_file,
                '-vf', 'fps=10,format=yuv420p',
                '-c:v', 'libx264',
                '-crf', '18',
                loop_video_path
            ]

            result_loop = subprocess.run(cmd_loop, capture_output=True, text=True, cwd=args.output)

            if result_loop.returncode == 0:
                print(f"Looping video created: {loop_video_path}")

            os.unlink(concat_file)

        else:
            print("ffmpeg not found or error occurred")
            print("You can create video manually using:")
            print(f"  ffmpeg -framerate 10 -i {frames_dir}/frame_%03d.png -c:v libx264 -crf 18 video.mp4")

    except FileNotFoundError:
        print("\nffmpeg not found. Install it to create videos automatically.")
        print("Download from: https://ffmpeg.org/download.html")
        print("\nOr create video manually:")
        print(f"  ffmpeg -framerate 10 -i {frames_dir}/frame_%03d.png -c:v libx264 -crf 18 video.mp4")

    print("\n" + "="*60)
    print("Done!")
    print("="*60)
    print(f"Grid: {grid_path}")
    print(f"Sequence: {sequence_path}")
    print(f"Frames: {frames_dir}/")


if __name__ == '__main__':
    main()
