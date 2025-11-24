"""
Test what happens when we denoise high-resolution noise with a low-res model
"""

import torch
from torchvision.utils import save_image
import os

from dit_texture import DiT_Texture, GaussianDiffusion


def ddim_sample(model, diffusion, noise, class_label, device, ddim_steps=100):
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

    parser = argparse.ArgumentParser(description='Test high-res noise denoising')
    parser.add_argument('--checkpoint', default='checkpoints/dit_texture_128_checkpoint_1.pt')
    parser.add_argument('--texture', type=str, default='swirly')
    parser.add_argument('--noise_size', type=int, default=1024, help='Size of noise to generate')
    parser.add_argument('--output', default='highres_noise_test')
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
    print(f"High-Res Noise Test ({args.noise_size}x{args.noise_size})")
    print("="*60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint.get('config', {})
    model_size = config.get('img_size', 128)

    model = DiT_Texture(
        img_size=model_size,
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
    print(f"Model size: {model_size}x{model_size}")
    print(f"Noise size: {args.noise_size}x{args.noise_size}")

    # Generate high-res noise
    torch.manual_seed(args.seed)
    noise = torch.randn(1, 3, args.noise_size, args.noise_size, device=device)

    # Output
    os.makedirs(args.output, exist_ok=True)

    # Save original noise
    noise_vis = (noise + 1) / 2
    save_image(noise_vis, os.path.join(args.output, 'original_noise.png'))

    print(f"\nDenoising {args.noise_size}x{args.noise_size} noise with {model_size}x{model_size} model...")

    # Try to denoise (this will likely fail or produce unexpected results)
    try:
        with torch.no_grad():
            img = ddim_sample(model, diffusion, noise, class_label, device, args.ddim_steps)

        # Save result
        sample = (img + 1) / 2
        save_image(sample, os.path.join(args.output, f'denoised_{args.noise_size}.png'))

        print(f"\nSuccess! Output shape: {img.shape}")
        print(f"Saved to: {args.output}")

    except Exception as e:
        print(f"\nError: {e}")
        print(f"This is expected - model expects {model_size}x{model_size} input")


if __name__ == '__main__':
    main()
