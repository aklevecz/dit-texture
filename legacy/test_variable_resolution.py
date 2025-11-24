"""
Test variable resolution support with positional embedding interpolation
"""

import torch
from torchvision.utils import save_image
import os

from dit_texture import DiT_Texture, GaussianDiffusion


def ddim_sample(model, diffusion, noise, class_label, device, ddim_steps=50):
    """DDIM sampling"""
    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    img = noise.clone()

    for i in timesteps:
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

    parser = argparse.ArgumentParser(description='Test variable resolution')
    parser.add_argument('--checkpoint', default='checkpoints/dit_texture_128_checkpoint_1.pt')
    parser.add_argument('--texture', type=str, default='swirly')
    parser.add_argument('--resolutions', type=int, nargs='+', default=[128, 256, 512],
                        help='Resolutions to test (must be divisible by patch_size)')
    parser.add_argument('--output', default='variable_resolution_test')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--ddim_steps', type=int, default=50)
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
    print("Variable Resolution Test")
    print("="*60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint.get('config', {})
    model_size = config.get('img_size', 128)
    patch_size = config.get('patch_size', 8)

    print(f"\nModel trained on: {model_size}x{model_size}")
    print(f"Patch size: {patch_size}")

    model = DiT_Texture(
        img_size=model_size,
        patch_size=patch_size,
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
    print(f"Testing resolutions: {args.resolutions}")

    # Output
    os.makedirs(args.output, exist_ok=True)

    # Test each resolution
    for resolution in args.resolutions:
        if resolution % patch_size != 0:
            print(f"\nSkipping {resolution}x{resolution} (not divisible by patch_size={patch_size})")
            continue

        print(f"\n{'='*60}")
        print(f"Testing {resolution}x{resolution}")
        print(f"{'='*60}")

        # Generate noise at this resolution
        torch.manual_seed(args.seed)
        noise = torch.randn(1, 3, resolution, resolution, device=device)

        try:
            # Denoise
            print(f"Denoising {resolution}x{resolution} noise...")
            with torch.no_grad():
                img = ddim_sample(model, diffusion, noise, class_label, device, args.ddim_steps)

            # Save result
            sample = (img + 1) / 2
            output_path = os.path.join(args.output, f'{args.texture}_{resolution}x{resolution}.png')
            save_image(sample, output_path)

            print(f"Success! Output shape: {img.shape}")
            print(f"Saved to: {output_path}")

        except Exception as e:
            print(f"Error at {resolution}x{resolution}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n{'='*60}")
    print("Variable resolution test complete!")
    print(f"Results saved to: {args.output}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
