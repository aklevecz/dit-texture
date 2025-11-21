"""
Generate multiple samples of a texture to find good ones to interpolate between
"""

import torch
from torchvision.utils import save_image
import os
from tqdm import tqdm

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

    parser = argparse.ArgumentParser(description='Generate multiple texture samples to pick from')
    parser.add_argument('--checkpoint', default='checkpoints/dit_texture_128_checkpoint_1.pt')
    parser.add_argument('--texture', type=str, default='striped')
    parser.add_argument('--num_samples', type=int, default=20, help='Number of samples to generate')
    parser.add_argument('--output', default='texture_samples')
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
    print(f"Generating {args.num_samples} samples of '{args.texture}' texture")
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

    # Output
    os.makedirs(args.output, exist_ok=True)

    print(f"\nGenerating {args.num_samples} samples...")

    all_samples = []
    for i in tqdm(range(args.num_samples)):
        # Use sequential seeds for reproducibility
        seed = i * 100
        torch.manual_seed(seed)
        noise = torch.randn(1, 3, img_size, img_size, device=device)

        with torch.no_grad():
            img = ddim_sample(model, diffusion, noise, class_label, device, args.ddim_steps)

        # Save individual
        sample = (img + 1) / 2
        save_image(sample, os.path.join(args.output, f'{args.texture}_seed{seed:04d}.png'))
        all_samples.append(sample)

        torch.cuda.empty_cache()

    # Save grid
    grid_tensor = torch.cat(all_samples, dim=0)
    grid_path = os.path.join(args.output, f'{args.texture}_all_samples.png')
    save_image(grid_tensor, grid_path, nrow=5)

    print(f"\nSaved {args.num_samples} individual samples to: {args.output}/")
    print(f"Grid: {grid_path}")
    print(f"\nLook at the samples and pick two good ones.")
    print(f"Note the seed numbers (e.g., seed0000, seed0100, etc.)")
    print(f"Then run same_texture_interpolation.py with --seed1 and --seed2")


if __name__ == '__main__':
    main()
