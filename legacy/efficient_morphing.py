"""
Memory-efficient morphing - generates each frame independently
"""

import torch
from torchvision.utils import save_image
import os
from tqdm import tqdm

from dit_texture import DiT_Texture, GaussianDiffusion


def ddim_denoise(model, diffusion, noise, class_emb, device, ddim_steps=100):
    """Single denoising pass"""
    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    img = noise.clone()
    original_forward = model.y_embedder.forward

    def custom_forward(labels):
        return class_emb

    model.y_embedder.forward = custom_forward

    for i in timesteps:
        t_tensor = torch.full((img.shape[0],), i, device=device, dtype=torch.long)

        with torch.no_grad():
            predicted_noise = model(img, t_tensor, torch.tensor([0], device=device))

        alpha_t = diffusion.alphas_cumprod[i]
        alpha_t_prev = diffusion.alphas_cumprod[timesteps[timesteps.index(i) + 1]] if i != timesteps[-1] else torch.tensor(1.0, device=device)

        pred_x0 = (img - torch.sqrt(1 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)
        pred_x0 = torch.clamp(pred_x0, -1, 1)

        dir_xt = torch.sqrt(1 - alpha_t_prev) * predicted_noise
        img = torch.sqrt(alpha_t_prev) * pred_x0 + dir_xt

    model.y_embedder.forward = original_forward

    return img


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Memory-efficient morphing')
    parser.add_argument('--checkpoint', default='checkpoints/dit_texture_128_checkpoint_1.pt')
    parser.add_argument('--texture1', type=str, default='striped')
    parser.add_argument('--texture2', type=str, default='dotted')
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--output', default='efficient_morphing')
    parser.add_argument('--seed1', type=int, default=42)
    parser.add_argument('--seed2', type=int, default=123)
    parser.add_argument('--ddim_steps', type=int, default=50)  # Reduced default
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
    print("Efficient Texture Morphing")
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

    # Setup diffusion
    diffusion = GaussianDiffusion(timesteps=1000, beta_schedule='cosine')
    diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)

    # Get classes
    class1_idx = TEXTURE_CATEGORIES.index(args.texture1)
    class2_idx = TEXTURE_CATEGORIES.index(args.texture2)

    print(f"\n{args.texture1} -> {args.texture2}")
    print(f"Steps: {args.steps}")
    print(f"DDIM steps: {args.ddim_steps}")

    # Generate noises ONCE
    torch.manual_seed(args.seed1)
    noise1 = torch.randn(1, 3, img_size, img_size, device=device)
    torch.manual_seed(args.seed2)
    noise2 = torch.randn(1, 3, img_size, img_size, device=device)

    # Get class embeddings ONCE
    with torch.no_grad():
        class_emb1 = model.y_embedder(torch.tensor([class1_idx], device=device))
        class_emb2 = model.y_embedder(torch.tensor([class2_idx], device=device))

    # Setup output
    os.makedirs(args.output, exist_ok=True)
    frames_dir = os.path.join(args.output, 'frames')
    os.makedirs(frames_dir, exist_ok=True)

    # Generate frames one at a time
    print("\nGenerating frames...")

    for i in tqdm(range(args.steps)):
        t = i / (args.steps - 1)

        # Multi-stage blending
        if t < 0.3:
            noise_weight = 0.9 - (t / 0.3) * 0.4
            class_weight = 0.95 - (t / 0.3) * 0.45
        elif t < 0.7:
            noise_weight = 0.5
            class_weight = 0.5
        else:
            progress = (t - 0.7) / 0.3
            noise_weight = 0.5 - progress * 0.4
            class_weight = 0.5 - progress * 0.45

        # Mix
        current_noise = noise_weight * noise1 + (1 - noise_weight) * noise2
        class_emb = class_weight * class_emb1 + (1 - class_weight) * class_emb2

        # Generate THIS frame
        with torch.no_grad():
            img = ddim_denoise(model, diffusion, current_noise, class_emb, device, args.ddim_steps)

        # Save immediately
        sample = (img + 1) / 2
        save_image(sample, os.path.join(frames_dir, f'frame_{i:03d}.png'))

        # Clear cache
        torch.cuda.empty_cache()

    # Create grid from saved frames
    print("\nCreating grid and video...")
    from PIL import Image
    frames = []
    for i in range(args.steps):
        frame = Image.open(os.path.join(frames_dir, f'frame_{i:03d}.png'))
        frames.append(frame)

    # Save grid
    import torchvision.transforms as T
    to_tensor = T.ToTensor()
    frame_tensors = [to_tensor(f) for f in frames]
    grid_tensor = torch.stack(frame_tensors)
    grid_path = os.path.join(args.output, f'{args.texture1}_to_{args.texture2}_morph.png')
    save_image(grid_tensor, grid_path, nrow=min(10, args.steps))

    # Video
    try:
        import subprocess
        video_path = os.path.join(args.output, f'{args.texture1}_to_{args.texture2}_morph.mp4')
        cmd = [
            'ffmpeg', '-y', '-framerate', '10',
            '-i', os.path.join(frames_dir, 'frame_%03d.png'),
            '-vf', 'fps=10,format=yuv420p',
            '-c:v', 'libx264', '-crf', '18',
            video_path
        ]
        subprocess.run(cmd, capture_output=True)
        print(f"\nVideo: {video_path}")
    except:
        pass

    print(f"Grid: {grid_path}")
    print(f"Frames: {frames_dir}/")
    print("\nDone!")


if __name__ == '__main__':
    main()
