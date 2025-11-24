"""
Iterative Downscale-Tile-Upscale for Detail Enhancement

Process:
1. Take 4K input image
2. Extract overlapping tiles (e.g., 1024x1024)
3. Downscale each tile (1024 → 512)
4. Upscale with SDXL detail enhancement (512 → 1024)
5. Reassemble tiles back to 4K with blending
"""

import torch
from PIL import Image
import argparse
from pathlib import Path
import numpy as np
import sys

# Fix torchvision import issue
import torchvision.transforms.functional as F_vision
if not hasattr(sys.modules['torchvision.transforms'], 'functional_tensor'):
    sys.modules['torchvision.transforms.functional_tensor'] = F_vision

from diffusers import StableDiffusionXLImg2ImgPipeline, AutoencoderKL


TEXTURE_PROMPTS = {
    'crystalline': 'crystalline texture, sharp crystal facets, mineral surface, high detail, macro photography',
    'woven': 'woven fabric texture, interlaced threads, textile pattern, high detail, macro photography',
    'striped': 'striped pattern, parallel lines, regular bands, high detail, macro photography',
    'banded': 'banded texture, horizontal stripes, layered pattern, high detail, macro photography',
    'marbled': 'marbled texture, swirling patterns, veined surface, high detail, macro photography',
    'dotted': 'dotted texture, regular spots, stippled pattern, high detail, macro photography',
    'bumpy': 'bumpy surface texture, raised irregularities, rough texture, high detail, macro photography',
    'honeycombed': 'honeycomb texture, hexagonal cells, cellular pattern, high detail, macro photography',
    'scaly': 'scaly texture, overlapping scales, reptilian surface, high detail, macro photography',
    'knitted': 'knitted fabric texture, interlocking loops, yarn pattern, high detail, macro photography'
}


def extract_tiles(image, tile_size=1024, overlap=128):
    """
    Extract overlapping tiles from image

    Returns: list of (tile, x, y) tuples
    """
    width, height = image.size
    tiles = []
    stride = tile_size - overlap

    y = 0
    while y < height:
        x = 0
        while x < width:
            # Extract tile
            right = min(x + tile_size, width)
            bottom = min(y + tile_size, height)

            # If we're at the edge, adjust to get full tile
            if right == width and right - x < tile_size:
                x = max(0, width - tile_size)
                right = width
            if bottom == height and bottom - y < tile_size:
                y = max(0, height - tile_size)
                bottom = height

            tile = image.crop((x, y, right, bottom))
            tiles.append((tile, x, y))

            x += stride
            if x >= width:
                break

        y += stride
        if y >= height:
            break

    return tiles


def process_tile(tile, texture_class, pipe, device, downscale_size=512,
                 strength=0.35, steps=30, guidance=8.0, seed=None):
    """
    Downscale tile, then upscale with SDXL enhancement
    """
    original_size = tile.size[0]

    # Step 1: Downscale
    tile_down = tile.resize((downscale_size, downscale_size), Image.LANCZOS)

    # Step 2: Upscale with SDXL
    prompt = TEXTURE_PROMPTS.get(texture_class, f'{texture_class} texture, high detail, macro photography')
    negative_prompt = "blurry, smooth, soft, low detail, painting, illustration, cartoon"

    # Set seed
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
    else:
        generator = None

    # Upscale back to original tile size with enhancement
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=tile_down,
        strength=strength,
        guidance_scale=guidance,
        num_inference_steps=steps,
        generator=generator,
        height=original_size,
        width=original_size
    ).images[0]

    return result


def create_blend_mask(tile_size, overlap):
    """
    Create feathering mask for tile blending
    """
    mask = np.ones((tile_size, tile_size), dtype=np.float32)

    if overlap > 0:
        # Feather edges
        for i in range(overlap):
            alpha = i / overlap
            mask[i, :] *= alpha  # Top
            mask[-(i+1), :] *= alpha  # Bottom
            mask[:, i] *= alpha  # Left
            mask[:, -(i+1)] *= alpha  # Right

    return mask


def reassemble_tiles(tiles_with_positions, output_size, tile_size, overlap):
    """
    Reassemble processed tiles with blending
    """
    width, height = output_size
    output = np.zeros((height, width, 3), dtype=np.float32)
    weight_map = np.zeros((height, width), dtype=np.float32)

    blend_mask = create_blend_mask(tile_size, overlap)

    for tile, x, y in tiles_with_positions:
        tile_array = np.array(tile, dtype=np.float32)
        tile_h, tile_w = tile_array.shape[:2]

        # Adjust mask if tile is smaller (edge tiles)
        if tile_h != tile_size or tile_w != tile_size:
            mask = create_blend_mask(tile_w, min(overlap, tile_w // 4))
            if tile_h != tile_w:
                mask = create_blend_mask(tile_h, min(overlap, tile_h // 4))
        else:
            mask = blend_mask

        # Blend tile into output
        output[y:y+tile_h, x:x+tile_w] += tile_array * mask[:tile_h, :tile_w, np.newaxis]
        weight_map[y:y+tile_h, x:x+tile_w] += mask[:tile_h, :tile_w]

    # Normalize by weights
    output = output / (weight_map[:, :, np.newaxis] + 1e-8)
    output = np.clip(output, 0, 255).astype(np.uint8)

    return Image.fromarray(output)


def iterative_tile_upscale(
    input_path,
    output_path,
    texture_class,
    tile_size=1024,
    overlap=128,
    downscale_size=512,
    strength=0.35,
    steps=30,
    guidance=8.0,
    seed=None
):
    """
    Full iterative downscale-tile-upscale pipeline
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Loading SDXL pipeline...")

    # Load SDXL pipeline
    vae = AutoencoderKL.from_pretrained(
        "madebyollin/sdxl-vae-fp16-fix",
        torch_dtype=torch.float16
    )

    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        vae=vae,
        torch_dtype=torch.float16,
        variant="fp16"
    ).to(device)

    pipe.enable_vae_tiling()
    print("Pipeline loaded!\n")

    # Load input image
    print(f"Loading input: {input_path}")
    image = Image.open(input_path).convert('RGB')
    print(f"Input size: {image.size[0]}x{image.size[1]}")

    # Extract tiles
    print(f"\nExtracting {tile_size}x{tile_size} tiles (overlap={overlap})...")
    tiles = extract_tiles(image, tile_size, overlap)
    print(f"Extracted {len(tiles)} tiles\n")

    # Process each tile
    processed_tiles = []
    for idx, (tile, x, y) in enumerate(tiles):
        print(f"Processing tile {idx+1}/{len(tiles)} at ({x}, {y})...")
        print(f"  Downscaling {tile.size[0]} -> {downscale_size}")
        print(f"  Upscaling with SDXL {downscale_size} -> {tile.size[0]}")

        processed_tile = process_tile(
            tile, texture_class, pipe, device,
            downscale_size, strength, steps, guidance, seed
        )

        processed_tiles.append((processed_tile, x, y))
        print(f"  Complete!\n")

    # Reassemble
    print("Reassembling tiles with blending...")
    result = reassemble_tiles(processed_tiles, image.size, tile_size, overlap)

    # Save
    result.save(output_path, quality=95)
    print(f"\nSaved to: {output_path}")
    print(f"Output size: {result.size}")

    # Cleanup
    del pipe
    del vae
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description='Iterative downscale-tile-upscale for detail enhancement')
    parser.add_argument('--input', type=str, required=True, help='Input 4K image')
    parser.add_argument('--output', type=str, required=True, help='Output path')
    parser.add_argument('--class', dest='texture_class', type=str, required=True,
                        help='Texture class name')
    parser.add_argument('--tile-size', type=int, default=1024,
                        help='Size of tiles to extract (default: 1024)')
    parser.add_argument('--overlap', type=int, default=128,
                        help='Tile overlap for blending (default: 128)')
    parser.add_argument('--downscale', type=int, default=512,
                        help='Downscale size before upscaling (default: 512)')
    parser.add_argument('--strength', type=float, default=0.35,
                        help='SDXL denoising strength (default: 0.35)')
    parser.add_argument('--steps', type=int, default=30,
                        help='SDXL inference steps (default: 30)')
    parser.add_argument('--guidance', type=float, default=8.0,
                        help='Guidance scale (default: 8.0)')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')

    args = parser.parse_args()

    print("\n" + "="*60)
    print("ITERATIVE DOWNSCALE-TILE-UPSCALE")
    print("="*60)
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Texture class: {args.texture_class}")
    print(f"Tile size: {args.tile_size}x{args.tile_size}")
    print(f"Overlap: {args.overlap}px")
    print(f"Downscale: {args.downscale}px")
    print(f"Strength: {args.strength}")
    print(f"Steps: {args.steps}")
    print(f"Guidance: {args.guidance}")
    if args.seed:
        print(f"Seed: {args.seed}")
    print("="*60 + "\n")

    iterative_tile_upscale(
        args.input,
        args.output,
        args.texture_class,
        args.tile_size,
        args.overlap,
        args.downscale,
        args.strength,
        args.steps,
        args.guidance,
        args.seed
    )

    print("\nDone!")


if __name__ == '__main__':
    main()
