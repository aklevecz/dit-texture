"""
Generate large textures by creating a grid of 256x256 tiles

This generates each tile independently at native resolution,
then stitches them together to create larger seamless textures.
"""

import torch
from torchvision.utils import save_image
from PIL import Image
import argparse
import numpy as np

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


def ddim_sample(model, diffusion, image_size, batch_size, channels, class_labels, device, ddim_steps=50):
    """DDIM sampling at native 256x256"""
    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    img = torch.randn((batch_size, channels, image_size, image_size), device=device)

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


def generate_large_texture(
    model,
    diffusion,
    device,
    texture_class,
    target_size=512,
    tile_size=256,
    steps=50,
    seed=None
):
    """
    Generate large texture by creating a grid of tiles

    Args:
        target_size: Final size (must be multiple of tile_size)
        tile_size: Size of each tile (256 for native resolution)
    """
    if seed is not None:
        torch.manual_seed(seed)

    class_idx = CATEGORIES.index(texture_class)

    # Calculate grid size
    tiles_per_side = target_size // tile_size

    print(f"Generating {tiles_per_side}x{tiles_per_side} grid of {tile_size}x{tile_size} tiles")

    # Generate all tiles
    all_tiles = []
    for i in range(tiles_per_side):
        row_tiles = []
        for j in range(tiles_per_side):
            print(f"Generating tile [{i},{j}]...", end=' ')

            class_labels = torch.tensor([class_idx], device=device, dtype=torch.long)

            with torch.no_grad():
                tile = ddim_sample(
                    model, diffusion, tile_size, 1, 3, class_labels, device, steps
                )

            # Normalize to [0, 1]
            tile = (tile + 1) / 2
            row_tiles.append(tile[0])
            print("Done")

        all_tiles.append(row_tiles)

    # Stitch tiles together
    rows = []
    for row in all_tiles:
        rows.append(torch.cat(row, dim=2))  # Concatenate along width

    final_image = torch.cat(rows, dim=1)  # Concatenate along height

    return final_image


def main():
    parser = argparse.ArgumentParser(description='Generate large textures from tiled generation')
    parser.add_argument('--class', dest='texture_class', type=str, required=True,
                        help=f'Texture class: {", ".join(CATEGORIES[:10])}...')
    parser.add_argument('--output', type=str, default='large_texture.png')
    parser.add_argument('--size', type=int, default=512, help='Target size (multiple of 256)')
    parser.add_argument('--tile-size', type=int, default=256, help='Tile size (native resolution)')
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--checkpoint', type=str, default='checkpoints/dit_rope_256_step_2000000.pt')

    args = parser.parse_args()

    if args.texture_class not in CATEGORIES:
        print(f"Error: '{args.texture_class}' not in categories")
        return

    if args.size % args.tile_size != 0:
        print(f"Error: size {args.size} must be multiple of tile_size {args.tile_size}")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Texture: {args.texture_class}")
    print(f"Target size: {args.size}x{args.size}")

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
    print("\nGenerating large texture...")
    large_texture = generate_large_texture(
        model, diffusion, device, args.texture_class,
        args.size, args.tile_size, args.steps, args.seed
    )

    # Save
    save_image(large_texture, args.output)
    print(f"\nSaved to: {args.output}")


if __name__ == '__main__':
    main()
