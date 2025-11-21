"""
Texture slideshow - discrete jumps between very different noise samples
No interpolation, just show distinct variations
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


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Texture slideshow - discrete variations')
    parser.add_argument('--checkpoint', default='checkpoints/dit_texture_128_checkpoint_1.pt')
    parser.add_argument('--texture', type=str, default='striped')
    parser.add_argument('--num_variations', type=int, default=20, help='Number of distinct variations')
    parser.add_argument('--frames_per_variation', type=int, default=10, help='How long to hold each variation')
    parser.add_argument('--output', default='texture_slideshow')
    parser.add_argument('--seed_start', type=int, default=0)
    parser.add_argument('--seed_step', type=int, default=1000, help='Gap between seeds (larger = more different)')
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
    print("Texture Slideshow - Discrete Variations")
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
    print(f"Variations: {args.num_variations}")
    print(f"Frames per variation: {args.frames_per_variation}")
    print(f"Total frames: {args.num_variations * args.frames_per_variation}")

    # Output
    os.makedirs(args.output, exist_ok=True)
    frames_dir = os.path.join(args.output, 'frames')
    os.makedirs(frames_dir, exist_ok=True)

    print("\nGenerating variations...")

    frame_idx = 0
    for var_idx in tqdm(range(args.num_variations)):
        # Generate distinct texture
        seed = args.seed_start + (var_idx * args.seed_step)
        torch.manual_seed(seed)
        noise = torch.randn(1, 3, img_size, img_size, device=device)

        with torch.no_grad():
            img = ddim_sample(model, diffusion, noise, class_label, device, args.ddim_steps)

        # Save this texture multiple times (hold it)
        sample = (img + 1) / 2
        for _ in range(args.frames_per_variation):
            save_image(sample, os.path.join(frames_dir, f'frame_{frame_idx:04d}.png'))
            frame_idx += 1

        torch.cuda.empty_cache()

    # Grid (sample every Nth frame to show variety)
    print("\nCreating grid and video...")
    sample_indices = list(range(0, frame_idx, args.frames_per_variation))
    frame_tensors = []
    for i in sample_indices:
        frame = Image.open(os.path.join(frames_dir, f'frame_{i:04d}.png'))
        import torchvision.transforms as T
        frame_tensors.append(T.ToTensor()(frame))

    grid_tensor = torch.stack(frame_tensors)
    grid_path = os.path.join(args.output, f'{args.texture}_variations_grid.png')
    save_image(grid_tensor, grid_path, nrow=min(5, args.num_variations))

    # Video
    try:
        video_path = os.path.join(args.output, f'{args.texture}_slideshow.mp4')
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
    print(f"\nSlideshow complete! Shows {args.num_variations} distinct variations.")


if __name__ == '__main__':
    main()
