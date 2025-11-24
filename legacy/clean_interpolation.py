"""
Clean, simple interpolation - NO fancy tricks, just slerp between two textures
"""

import torch
from torchvision.utils import save_image
from PIL import Image
import os
from tqdm import tqdm
import subprocess

from dit_texture import DiT_Texture, GaussianDiffusion


def slerp(v0, v1, t):
    """Spherical linear interpolation"""
    v0 = v0.flatten()
    v1 = v1.flatten()

    v0_norm = v0 / (v0.norm() + 1e-8)
    v1_norm = v1 / (v1.norm() + 1e-8)

    dot = (v0_norm * v1_norm).sum()
    dot = torch.clamp(dot, -1.0, 1.0)

    theta = torch.acos(dot)

    if theta.abs() < 1e-3:
        result = (1 - t) * v0 + t * v1
    else:
        result = (torch.sin((1 - t) * theta) / torch.sin(theta)) * v0 + \
                 (torch.sin(t * theta) / torch.sin(theta)) * v1

    return result.reshape(v0.shape)


def ddim_sample(model, diffusion, noise, class_idx, device, ddim_steps=100):
    """Standard DDIM sampling - NO HACKS"""
    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    img = noise.clone()
    class_label = torch.tensor([class_idx], device=device)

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

    parser = argparse.ArgumentParser(description='Clean texture interpolation')
    parser.add_argument('--checkpoint', default='checkpoints/dit_texture_128_checkpoint_1.pt')
    parser.add_argument('--texture1', type=str, default='striped')
    parser.add_argument('--texture2', type=str, default='dotted')
    parser.add_argument('--steps', type=int, default=50, help='Number of interpolation frames')
    parser.add_argument('--output', default='clean_interpolation')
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
    print("Clean Texture Interpolation")
    print("="*60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load model
    print(f"\nLoading checkpoint...")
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

    # Get class indices
    class1_idx = TEXTURE_CATEGORIES.index(args.texture1)
    class2_idx = TEXTURE_CATEGORIES.index(args.texture2)

    print(f"\n{args.texture1} (class {class1_idx}) -> {args.texture2} (class {class2_idx})")
    print(f"Steps: {args.steps}")
    print(f"DDIM steps: {args.ddim_steps}")

    # Create noises
    torch.manual_seed(args.seed1)
    noise1 = torch.randn(1, 3, img_size, img_size, device=device)

    torch.manual_seed(args.seed2)
    noise2 = torch.randn(1, 3, img_size, img_size, device=device)

    # Setup output
    os.makedirs(args.output, exist_ok=True)
    frames_dir = os.path.join(args.output, 'frames')
    os.makedirs(frames_dir, exist_ok=True)

    print("\nGenerating interpolation frames...")
    print("Strategy: Generate endpoints fully, interpolate in image space")

    # First generate the two endpoint textures
    print(f"\nGenerating {args.texture1}...")
    with torch.no_grad():
        img1 = ddim_sample(model, diffusion, noise1, class1_idx, device, args.ddim_steps)

    print(f"Generating {args.texture2}...")
    with torch.no_grad():
        img2 = ddim_sample(model, diffusion, noise2, class2_idx, device, args.ddim_steps)

    # Now just interpolate in image space
    print("\nInterpolating between generated images...")
    for i in tqdm(range(args.steps)):
        t = i / (args.steps - 1)

        # Simple linear interpolation in pixel space
        interp_img = (1 - t) * img1 + t * img2

        # Save
        sample = (interp_img + 1) / 2
        save_image(sample, os.path.join(frames_dir, f'frame_{i:03d}.png'))

    # Create grid
    print("\nCreating grid and video...")
    frame_tensors = []
    for i in range(args.steps):
        frame = Image.open(os.path.join(frames_dir, f'frame_{i:03d}.png'))
        import torchvision.transforms as T
        frame_tensors.append(T.ToTensor()(frame))

    grid_tensor = torch.stack(frame_tensors)
    grid_path = os.path.join(args.output, f'{args.texture1}_to_{args.texture2}.png')
    save_image(grid_tensor, grid_path, nrow=min(10, args.steps))

    # Video
    try:
        video_path = os.path.join(args.output, f'{args.texture1}_to_{args.texture2}.mp4')
        cmd = [
            'ffmpeg', '-y', '-framerate', '10',
            '-i', os.path.join(frames_dir, 'frame_%03d.png'),
            '-vf', 'fps=10,format=yuv420p',
            '-c:v', 'libx264', '-crf', '18',
            video_path
        ]
        result = subprocess.run(cmd, capture_output=True)
        if result.returncode == 0:
            print(f"\nVideo: {video_path}")
    except:
        pass

    print(f"Grid: {grid_path}")
    print(f"Frames: {frames_dir}/")
    print("\nDone! This is simple pixel-space interpolation (crossfade).")
    print("Endpoints should look perfect, middle frames will be a blend.")


if __name__ == '__main__':
    main()
