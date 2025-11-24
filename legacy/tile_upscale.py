"""
Tile-based upscaling: Process 256x256 tiles of a larger image
"""

import torch
from torchvision.utils import save_image
from PIL import Image
import torchvision.transforms as transforms
import argparse
import math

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


def ddim_sample_img2img(model, diffusion, init_image, class_labels, device, strength=0.3, ddim_steps=50):
    """DDIM img2img sampling"""
    batch_size = init_image.shape[0]

    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    start_step = int(strength * len(timesteps))
    start_timestep = timesteps[0] if start_step >= len(timesteps) else timesteps[start_step]

    noise = torch.randn_like(init_image)
    t_start = torch.full((batch_size,), start_timestep, device=device, dtype=torch.long)
    img = diffusion.q_sample(init_image, t_start, noise=noise)

    start_idx = timesteps.index(start_timestep)

    for idx in range(start_idx):
        i = timesteps[idx]
        t_tensor = torch.full((batch_size,), i, device=device, dtype=torch.long)
        predicted_noise = model(img, t_tensor, class_labels)

        alpha_t = diffusion.alphas_cumprod[i]
        alpha_t_prev = diffusion.alphas_cumprod[timesteps[idx + 1]] if idx + 1 < len(timesteps) else torch.tensor(1.0, device=device)

        pred_x0 = (img - torch.sqrt(1 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)
        pred_x0 = torch.clamp(pred_x0, -1, 1)

        dir_xt = torch.sqrt(1 - alpha_t_prev) * predicted_noise
        img = torch.sqrt(alpha_t_prev) * pred_x0 + dir_xt

    return img


def upscale_tiled(
    image_path,
    output_path,
    model,
    diffusion,
    device,
    target_size=512,
    texture_class=None,
    tile_size=256,
    overlap=32,
    strength=0.3,
    steps=50
):
    """
    Tile-based upscaling: process overlapping 256x256 tiles
    """
    # Auto-detect class
    if texture_class is None:
        for cat in CATEGORIES:
            if cat in image_path:
                texture_class = cat
                break
        if texture_class is None:
            raise ValueError(f"Could not detect texture class from path: {image_path}")

    class_idx = CATEGORIES.index(texture_class)
    class_labels = torch.tensor([class_idx], device=device, dtype=torch.long)

    # Load and resize image using bicubic
    transform = transforms.Compose([
        transforms.Resize(target_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    image = Image.open(image_path).convert('RGB')
    full_img = transform(image).to(device)  # (3, H, W)

    C, H, W = full_img.shape

    # Create output tensor
    output_img = torch.zeros_like(full_img)
    weight_map = torch.zeros(1, H, W, device=device)

    stride = tile_size - overlap

    print(f"Processing {math.ceil(H/stride) * math.ceil(W/stride)} tiles...")

    with torch.no_grad():
        for y in range(0, H - tile_size + 1, stride):
            for x in range(0, W - tile_size + 1, stride):
                # Extract tile
                tile = full_img[:, y:y+tile_size, x:x+tile_size].unsqueeze(0)  # (1, 3, tile_size, tile_size)

                # Process tile
                processed_tile = ddim_sample_img2img(
                    model, diffusion, tile, class_labels, device, strength, steps
                )

                # Add to output with feathering
                output_img[:, y:y+tile_size, x:x+tile_size] += processed_tile[0]
                weight_map[:, y:y+tile_size, x:x+tile_size] += 1

        # Average overlapping regions
        output_img = output_img / weight_map

    # Save
    output_img = (output_img + 1) / 2
    save_image(output_img, output_path)


def main():
    parser = argparse.ArgumentParser(description='Tile-based upscaling with DiT-RoPE')
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--size', type=int, default=512)
    parser.add_argument('--tile-size', type=int, default=256)
    parser.add_argument('--overlap', type=int, default=32)
    parser.add_argument('--strength', type=float, default=0.3)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--checkpoint', type=str, default='checkpoints/dit_rope_256_step_2000000.pt')
    parser.add_argument('--class', dest='texture_class', type=str, default=None)

    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Target size: {args.size}x{args.size}")
    print(f"Tile size: {args.tile_size}x{args.tile_size}")
    print(f"Overlap: {args.overlap}px")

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
    diffusion.sqrt_alphas_cumprod = diffusion.sqrt_alphas_cumprod.to(device)
    diffusion.sqrt_one_minus_alphas_cumprod = diffusion.sqrt_one_minus_alphas_cumprod.to(device)

    # Upscale
    upscale_tiled(
        args.input, args.output, model, diffusion, device,
        args.size, args.texture_class, args.tile_size, args.overlap,
        args.strength, args.steps
    )

    print(f"\nOutput saved to: {args.output}")


if __name__ == '__main__':
    main()
