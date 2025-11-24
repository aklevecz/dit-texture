"""
Texture upscaling using MultiDiffusion algorithm with SDXL

This implements the MultiDiffusion algorithm for seamless tiled upscaling
with SDXL, processing overlapping tiles and blending them with Gaussian weights.

Based on: "MultiDiffusion: Fusing Diffusion Paths for Controlled Image Generation"
"""

import torch
import torch.nn.functional as F
from diffusers import StableDiffusionXLImg2ImgPipeline
from PIL import Image
import numpy as np
import argparse
import math


TEXTURE_PROMPTS = {
    'woven': 'macro photography of woven fabric, extreme detail, intricate fibers, high resolution texture',
    'striped': 'macro photography of wood grain, natural striations, detailed surface, high resolution texture',
    'crystalline': 'macro photography of crystal mineral surface, intricate facets and details, high resolution texture',
    'dotted': 'macro photography of dotted surface, detailed texture, high resolution',
    'banded': 'macro photography of banded stone, natural layering, detailed texture, high resolution',
    'bumpy': 'macro photography of textured surface, raised details, high resolution texture',
    'marbled': 'macro photography of marble stone, natural veining, detailed texture, high resolution',
    'honeycomb': 'macro photography of honeycomb pattern, geometric detail, high resolution texture',
    'default': 'macro photography of natural texture, extreme detail, high resolution surface detail'
}


def gaussian_weights(tile_width, tile_height, batch_size=1, device='cuda'):
    """Generate Gaussian weight mask for tile blending"""
    # Create 1D Gaussian for each dimension
    x = torch.linspace(-1, 1, tile_width, device=device)
    y = torch.linspace(-1, 1, tile_height, device=device)

    # Gaussian function
    gaussian_x = torch.exp(-2 * x**2)
    gaussian_y = torch.exp(-2 * y**2)

    # Outer product to get 2D Gaussian
    weight_map = gaussian_y[:, None] * gaussian_x[None, :]
    weight_map = weight_map / weight_map.max()  # Normalize to [0, 1]

    return weight_map.unsqueeze(0).unsqueeze(0).repeat(batch_size, 1, 1, 1)


def get_tiles(height, width, tile_height=1024, tile_width=1024, overlap=256):
    """Generate tile coordinates with overlap"""
    tiles = []

    stride_h = tile_height - overlap
    stride_w = tile_width - overlap

    for y in range(0, height, stride_h):
        for x in range(0, width, stride_w):
            y_end = min(y + tile_height, height)
            x_end = min(x + tile_width, width)

            # Adjust start if at edge
            y_start = max(0, y_end - tile_height)
            x_start = max(0, x_end - tile_width)

            tiles.append((y_start, y_end, x_start, x_end))

    return tiles


def upscale_multidiffusion(
    input_path,
    output_path,
    texture_class=None,
    target_size=4096,
    tile_size=1024,
    overlap=256,
    strength=0.4,
    num_steps=30,
    guidance_scale=8.0,
    seed=None
):
    """
    Upscale using MultiDiffusion tiled approach with SDXL

    Args:
        input_path: Input texture path
        output_path: Output path
        texture_class: Texture category
        target_size: Target resolution
        tile_size: Size of each processing tile
        overlap: Overlap between tiles
        strength: Denoising strength
        num_steps: Diffusion steps
        guidance_scale: CFG scale
        seed: Random seed
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Loading SDXL img2img pipeline...")

    # Load pipeline
    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True
    ).to(device)

    pipe.enable_vae_tiling()
    pipe.enable_model_cpu_offload()

    print("Pipeline loaded!")

    # Seed
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
        print(f"Using seed: {seed}")
    else:
        generator = torch.Generator(device=device)

    # Load and upscale input
    print(f"Loading input: {input_path}")
    img = Image.open(input_path).convert('RGB')
    img_upscaled = img.resize((target_size, target_size), Image.LANCZOS)
    print(f"Upscaled to: {img_upscaled.size}")

    # Get prompt
    if texture_class:
        prompt = TEXTURE_PROMPTS.get(texture_class, TEXTURE_PROMPTS['default'])
        print(f"Using prompt: {prompt}")
    else:
        prompt = TEXTURE_PROMPTS['default']

    negative_prompt = "painting, drawing, illustration, smooth, blurry, soft, low detail, watercolor, cartoon, artificial, plastic"

    # Get tiles
    tiles = get_tiles(target_size, target_size, tile_size, tile_size, overlap)
    print(f"\nProcessing {len(tiles)} tiles ({tile_size}x{tile_size}, overlap: {overlap}px)")
    print(f"Steps: {num_steps}, Strength: {strength}, Guidance: {guidance_scale}")

    # Create output tensors
    img_tensor = torch.zeros((1, 3, target_size, target_size), device=device, dtype=torch.float32)
    weight_tensor = torch.zeros((1, 1, target_size, target_size), device=device, dtype=torch.float32)

    # Generate Gaussian weights for blending
    tile_weights = gaussian_weights(tile_size, tile_size, device=device)

    # Process each tile
    for idx, (y1, y2, x1, x2) in enumerate(tiles):
        print(f"Tile {idx+1}/{len(tiles)}: [{y1}:{y2}, {x1}:{x2}]", end=' ... ')

        # Extract tile
        tile_img = img_upscaled.crop((x1, y1, x2, y2))

        # Generate with same seed for consistency
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=tile_img,
            strength=strength,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            generator=generator
        ).images[0]

        # Convert to tensor
        result_tensor = torch.from_numpy(np.array(result)).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0

        # Add weighted tile to output
        img_tensor[:, :, y1:y2, x1:x2] += result_tensor * tile_weights
        weight_tensor[:, :, y1:y2, x1:x2] += tile_weights

        print("done")

    # Normalize by weights
    img_tensor = img_tensor / weight_tensor.clamp(min=1e-8)

    # Convert to PIL
    result_np = (img_tensor[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    result = Image.fromarray(result_np)

    # Save
    result.save(output_path, quality=95)
    print(f"\nSaved to: {output_path}")
    print(f"Size: {result.size}")


def main():
    parser = argparse.ArgumentParser(description='Upscale textures with MultiDiffusion + SDXL')
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--size', type=int, default=4096)
    parser.add_argument('--tile-size', type=int, default=1024)
    parser.add_argument('--overlap', type=int, default=256)
    parser.add_argument('--class', dest='texture_class', type=str, default=None)
    parser.add_argument('--strength', type=float, default=0.4)
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--guidance', type=float, default=8.0)
    parser.add_argument('--seed', type=int, default=None)

    args = parser.parse_args()

    # Auto-detect class
    if args.texture_class is None:
        for key in TEXTURE_PROMPTS.keys():
            if key in args.input.lower():
                args.texture_class = key
                print(f"Auto-detected texture class: {args.texture_class}")
                break

    upscale_multidiffusion(
        args.input,
        args.output,
        args.texture_class,
        args.size,
        args.tile_size,
        args.overlap,
        args.strength,
        args.steps,
        args.guidance,
        args.seed
    )


if __name__ == '__main__':
    main()
