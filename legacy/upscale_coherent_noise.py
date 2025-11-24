"""
Coherent noise upscaling: Generate large noise, then denoise in 256x256 tiles

The key insight: Use one large coherent noise field, then process it in tiles.
This maintains consistency across tile boundaries since the noise is continuous.
"""

import torch
from torchvision.utils import save_image
import argparse
from tqdm import tqdm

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


def ddim_sample_from_noise(model, diffusion, noisy_image, class_labels, device, ddim_steps=50):
    """
    DDIM sampling starting from provided noise

    Args:
        noisy_image: (1, 3, 256, 256) - pre-generated noise at t=T
        class_labels: (1,) - class index
        device: device
        ddim_steps: number of denoising steps
    """
    batch_size = noisy_image.shape[0]

    # DDIM timesteps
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


def upscale_with_coherent_noise(
    texture_class,
    model,
    diffusion,
    device,
    target_size=512,
    tile_size=256,
    overlap=32,
    steps=50,
    seed=None
):
    """
    Generate large texture using coherent noise field processed in tiles

    Args:
        target_size: Output size (e.g., 512, 1024)
        tile_size: Processing tile size (256 for native resolution)
        overlap: Overlap between tiles in pixels
        steps: DDIM steps
        seed: Random seed
    """
    if seed is not None:
        torch.manual_seed(seed)

    class_idx = CATEGORIES.index(texture_class)
    class_labels = torch.tensor([class_idx], device=device, dtype=torch.long)

    # Generate ONE large coherent noise field
    print(f"Generating coherent noise field: {target_size}x{target_size}")
    large_noise = torch.randn(1, 3, target_size, target_size, device=device)

    # Prepare output
    output = torch.zeros(1, 3, target_size, target_size, device=device)
    weight_map = torch.zeros(1, 1, target_size, target_size, device=device)

    stride = tile_size - overlap

    # Calculate number of tiles
    num_tiles_h = (target_size - tile_size) // stride + 1
    num_tiles_w = (target_size - tile_size) // stride + 1
    total_tiles = num_tiles_h * num_tiles_w

    print(f"Processing {total_tiles} overlapping tiles ({num_tiles_h}x{num_tiles_w})")
    print(f"Tile size: {tile_size}x{tile_size}, Overlap: {overlap}px")

    with torch.no_grad():
        tile_idx = 0
        for y in range(0, target_size - tile_size + 1, stride):
            for x in range(0, target_size - tile_size + 1, stride):
                tile_idx += 1
                print(f"Tile {tile_idx}/{total_tiles}: [{y}:{y+tile_size}, {x}:{x+tile_size}]")

                # Extract tile from large noise
                noise_tile = large_noise[:, :, y:y+tile_size, x:x+tile_size]

                # Denoise this tile
                denoised_tile = ddim_sample_from_noise(
                    model, diffusion, noise_tile, class_labels, device, steps
                )

                # Create blend weight (higher in center, lower at edges)
                tile_weight = torch.ones(1, 1, tile_size, tile_size, device=device)

                # Feathering at edges
                if overlap > 0:
                    for i in range(overlap):
                        alpha = i / overlap
                        # Top edge
                        tile_weight[:, :, i, :] *= alpha
                        # Bottom edge
                        tile_weight[:, :, -(i+1), :] *= alpha
                        # Left edge
                        tile_weight[:, :, :, i] *= alpha
                        # Right edge
                        tile_weight[:, :, :, -(i+1)] *= alpha

                # Add to output with blending
                output[:, :, y:y+tile_size, x:x+tile_size] += denoised_tile * tile_weight
                weight_map[:, :, y:y+tile_size, x:x+tile_size] += tile_weight

    # Normalize by weight
    output = output / weight_map

    return output


def main():
    parser = argparse.ArgumentParser(description='Upscale with coherent noise tiling')
    parser.add_argument('--class', dest='texture_class', type=str, required=True)
    parser.add_argument('--output', type=str, default='coherent_upscale.png')
    parser.add_argument('--size', type=int, default=512, help='Target size')
    parser.add_argument('--tile-size', type=int, default=256, help='Tile size (native resolution)')
    parser.add_argument('--overlap', type=int, default=32, help='Tile overlap')
    parser.add_argument('--steps', type=int, default=50, help='DDIM steps')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--checkpoint', type=str, default='checkpoints/dit_rope_256_step_2000000.pt')

    args = parser.parse_args()

    if args.texture_class not in CATEGORIES:
        print(f"Error: '{args.texture_class}' not in categories")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Texture class: {args.texture_class}")
    print(f"Target size: {args.size}x{args.size}\n")

    # Load model
    print(f"Loading checkpoint: {args.checkpoint}")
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

    print(f"Model loaded from step {checkpoint['step']}\n")

    # Generate
    output = upscale_with_coherent_noise(
        args.texture_class, model, diffusion, device,
        args.size, args.tile_size, args.overlap, args.steps, args.seed
    )

    # Save
    output = (output + 1) / 2
    save_image(output[0], args.output)

    print(f"\n{'='*60}")
    print(f"Saved to: {args.output}")
    print(f"Size: {args.size}x{args.size}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
