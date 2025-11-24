"""
Upscaling with High-Frequency Detail Injection

Approach:
1. Generate base texture with coherent noise tiling
2. Extract high-frequency details from original DTD textures
3. Inject scaled high-frequency noise to add micro-detail
4. Blend with frequency-based weighting
"""

import torch
from torchvision.utils import save_image
from PIL import Image
import torchvision.transforms as transforms
import torch.nn.functional as F
import argparse
import numpy as np
import os
import random

from dit_texture_rope import DiT_Texture_RoPE, GaussianDiffusion


CATEGORIES = [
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


def extract_high_freq(image, kernel_size=3):
    """
    Extract high-frequency details using high-pass filter

    Returns high-frequency component of the image
    """
    # Gaussian blur to get low-frequency
    low_freq = F.avg_pool2d(image, kernel_size=kernel_size, stride=1, padding=kernel_size//2)

    # High-frequency = original - low-frequency
    high_freq = image - low_freq

    return high_freq


def load_dtd_texture_samples(category, num_samples=5):
    """Load random samples from DTD dataset for this category"""
    dtd_path = 'dtd/images'
    category_path = os.path.join(dtd_path, category)

    if not os.path.exists(category_path):
        print(f"Warning: DTD path not found: {category_path}")
        return None

    files = [f for f in os.listdir(category_path) if f.endswith('.jpg')]

    if len(files) == 0:
        return None

    # Sample random images
    sampled_files = random.sample(files, min(num_samples, len(files)))

    images = []
    for f in sampled_files:
        img_path = os.path.join(category_path, f)
        img = Image.open(img_path).convert('RGB')

        # Resize to consistent size and convert to tensor
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(256),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        img_tensor = transform(img)
        images.append(img_tensor)

    return torch.stack(images)


def ddim_sample_from_noise(model, diffusion, noisy_image, class_labels, device, ddim_steps=50):
    """DDIM sampling from provided noise"""
    batch_size = noisy_image.shape[0]

    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    img = noisy_image

    for i in timesteps:
        t_tensor = torch.full((batch_size,), i, device=device, dtype=torch.long)
        predicted_noise = model(img, t_tensor, class_labels)

        alpha_t = diffusion.alphas_cumprod[i]
        alpha_t_prev = diffusion.alphas_cumprod[timesteps[timesteps.index(i) + 1]] if i != timesteps[-1] else torch.tensor(1.0, device=device)

        pred_x0 = (img - torch.sqrt(1 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)
        pred_x0 = torch.clamp(pred_x0, -1, 1)

        dir_xt = torch.sqrt(1 - alpha_t_prev) * predicted_noise
        img = torch.sqrt(alpha_t_prev) * pred_x0 + dir_xt

    return img


def upscale_with_detail_injection(
    texture_class,
    model,
    diffusion,
    device,
    target_size=512,
    tile_size=256,
    overlap=64,
    detail_strength=0.3,
    steps=50,
    seed=None
):
    """
    Upscale with high-frequency detail injection from DTD samples
    """
    if seed is not None:
        torch.manual_seed(seed)
        random.seed(seed)

    class_idx = CATEGORIES.index(texture_class)
    class_labels = torch.tensor([class_idx], device=device, dtype=torch.long)

    # Load DTD samples for high-frequency extraction
    print("Loading DTD texture samples for detail extraction...")
    dtd_samples = load_dtd_texture_samples(texture_class, num_samples=5)

    if dtd_samples is not None:
        dtd_samples = dtd_samples.to(device)
        # Extract high-frequency details from DTD samples
        dtd_high_freq = extract_high_freq(dtd_samples, kernel_size=5)
        # Average across samples
        avg_high_freq = dtd_high_freq.mean(dim=0, keepdim=True)
        print(f"Extracted high-frequency details from {len(dtd_samples)} DTD samples")
    else:
        print("DTD samples not found, using synthetic high-frequency noise")
        avg_high_freq = None

    # Generate coherent noise
    print(f"Generating coherent noise field: {target_size}x{target_size}")
    large_noise = torch.randn(1, 3, target_size, target_size, device=device)

    # Prepare output
    output = torch.zeros(1, 3, target_size, target_size, device=device)
    weight_map = torch.zeros(1, 1, target_size, target_size, device=device)

    stride = tile_size - overlap
    num_tiles_h = (target_size - tile_size) // stride + 1
    num_tiles_w = (target_size - tile_size) // stride + 1
    total_tiles = num_tiles_h * num_tiles_w

    print(f"Processing {total_tiles} tiles with detail injection...")

    with torch.no_grad():
        tile_idx = 0
        for y in range(0, target_size - tile_size + 1, stride):
            for x in range(0, target_size - tile_size + 1, stride):
                tile_idx += 1
                print(f"Tile {tile_idx}/{total_tiles}", end='\r')

                # Extract noise tile
                noise_tile = large_noise[:, :, y:y+tile_size, x:x+tile_size]

                # Denoise tile
                denoised_tile = ddim_sample_from_noise(
                    model, diffusion, noise_tile, class_labels, device, steps
                )

                # Inject high-frequency detail
                if avg_high_freq is not None:
                    # Resize high-freq pattern to tile size
                    hf_detail = F.interpolate(avg_high_freq, size=(tile_size, tile_size), mode='bilinear')
                    # Add scaled high-frequency detail
                    denoised_tile = denoised_tile + detail_strength * hf_detail
                    denoised_tile = torch.clamp(denoised_tile, -1, 1)
                else:
                    # Use synthetic high-frequency noise
                    synth_hf = torch.randn_like(denoised_tile) * 0.1
                    synth_hf = extract_high_freq(synth_hf, kernel_size=3)
                    denoised_tile = denoised_tile + detail_strength * synth_hf
                    denoised_tile = torch.clamp(denoised_tile, -1, 1)

                # Blending weight with feathering
                tile_weight = torch.ones(1, 1, tile_size, tile_size, device=device)
                if overlap > 0:
                    for i in range(overlap):
                        alpha = i / overlap
                        tile_weight[:, :, i, :] *= alpha
                        tile_weight[:, :, -(i+1), :] *= alpha
                        tile_weight[:, :, :, i] *= alpha
                        tile_weight[:, :, :, -(i+1)] *= alpha

                # Add to output
                output[:, :, y:y+tile_size, x:x+tile_size] += denoised_tile * tile_weight
                weight_map[:, :, y:y+tile_size, x:x+tile_size] += tile_weight

    # Normalize
    output = output / weight_map
    print("\nDetail injection complete!")

    return output


def main():
    parser = argparse.ArgumentParser(description='Upscale with detail injection')
    parser.add_argument('--class', dest='texture_class', type=str, required=True)
    parser.add_argument('--output', type=str, default='detail_upscale.png')
    parser.add_argument('--size', type=int, default=512)
    parser.add_argument('--tile-size', type=int, default=256)
    parser.add_argument('--overlap', type=int, default=64)
    parser.add_argument('--detail-strength', type=float, default=0.3,
                        help='Strength of injected detail (0.0-1.0)')
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--checkpoint', type=str, default='checkpoints/dit_rope_256_step_2000000.pt')

    args = parser.parse_args()

    if args.texture_class not in CATEGORIES:
        print(f"Error: '{args.texture_class}' not in categories")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Texture: {args.texture_class}")
    print(f"Target size: {args.size}x{args.size}")
    print(f"Detail strength: {args.detail_strength}\n")

    # Load model
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint['config']

    model = DiT_Texture_RoPE(
        img_size=config['img_size'],
        patch_size=config['patch_size'],
        in_channels=config['in_channels'],
        hidden_size=config['hidden_size'],
        depth=config['depth'],
        num_heads=config['num_heads'],
        mlp_ratio=config['mlp_ratio'],
        num_classes=config['num_classes']
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    diffusion = GaussianDiffusion(
        timesteps=config['timesteps'],
        beta_schedule=config['beta_schedule']
    )
    diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)

    # Generate
    output = upscale_with_detail_injection(
        args.texture_class, model, diffusion, device,
        args.size, args.tile_size, args.overlap, args.detail_strength,
        args.steps, args.seed
    )

    # Save
    output = (output + 1) / 2
    save_image(output[0], args.output)

    print(f"\n{'='*60}")
    print(f"Saved to: {args.output}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
