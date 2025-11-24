"""
Upscale textures using SDXL + ControlNet Tile with TILE-BASED processing for fine detail

This processes the upscaled image in smaller tiles to add intricate
high-frequency details while preserving the organic texture structure.

Requires: diffusers, controlnet_aux
Install: pip install diffusers controlnet_aux accelerate
"""

import torch
from diffusers import StableDiffusionXLControlNetPipeline, ControlNetModel
from PIL import Image
import argparse
from torchvision import transforms
import torch.nn.functional as F
import numpy as np


TEXTURE_PROMPTS = {
    'woven': 'woven fabric texture, detailed weave pattern, high resolution, intricate fiber detail',
    'striped': 'wood grain texture, vertical stripes, natural wood pattern, detailed grain, high resolution',
    'crystalline': 'crystalline mineral texture, crystal structure, detailed facets, high resolution',
    'dotted': 'dotted pattern texture, regular dots, detailed surface, high resolution',
    'banded': 'banded pattern texture, parallel bands, detailed striations, high resolution',
    'bumpy': 'bumpy surface texture, raised bumps, detailed relief, high resolution',
    'marbled': 'marble texture, veined pattern, natural stone, detailed veins, high resolution',
    'honeycomb': 'honeycomb pattern, hexagonal cells, detailed structure, high resolution',
    'default': 'detailed texture, high resolution, intricate surface pattern'
}


def get_texture_prompt(texture_class):
    """Get appropriate prompt for texture class"""
    return TEXTURE_PROMPTS.get(texture_class, TEXTURE_PROMPTS['default'])


def upscale_with_sdxl_tiled(
    input_path,
    output_path,
    texture_class=None,
    target_size=1024,
    tile_size=512,
    overlap=64,
    prompt_strength=0.35,
    num_steps=20,
    controlnet_strength=0.9,
    seed=None
):
    """
    Upscale using SDXL + ControlNet Tile with tiled processing

    Args:
        input_path: Input 256x256 texture
        output_path: Output path
        texture_class: Texture category for prompt
        target_size: Target resolution
        tile_size: Size of each tile to process (smaller = finer detail)
        overlap: Overlap between tiles for blending
        prompt_strength: How much to follow the prompt (denoising strength)
        num_steps: Number of diffusion steps
        controlnet_strength: ControlNet conditioning strength
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Loading SDXL + ControlNet Tile...")

    # Load ControlNet Tile model
    controlnet = ControlNetModel.from_pretrained(
        "xinsir/controlnet-tile-sdxl-1.0",
        torch_dtype=torch.float16
    )

    # Load SDXL with ControlNet
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        controlnet=controlnet,
        torch_dtype=torch.float16,
        variant="fp16"
    ).to(device)

    # Enable optimizations
    pipe.enable_model_cpu_offload()
    pipe.enable_vae_tiling()

    # Set seed for consistency if provided
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
        print(f"Using seed: {seed}")
    else:
        generator = None

    print("Models loaded!")

    # Load and prepare input
    print(f"Loading input: {input_path}")
    img = Image.open(input_path).convert('RGB')

    # Upscale with bicubic first
    img_upscaled = img.resize((target_size, target_size), Image.BICUBIC)

    # Get texture-specific prompt
    if texture_class:
        prompt = get_texture_prompt(texture_class)
        print(f"Using prompt: {prompt}")
    else:
        prompt = TEXTURE_PROMPTS['default']

    # Negative prompt for organic texture
    negative_prompt = "blurry, low quality, distorted, artifacts, jpeg artifacts, watermark, painted, smooth, plastic, artificial"

    # Convert to numpy for tiled processing
    img_array = np.array(img_upscaled)
    result_array = np.zeros_like(img_array, dtype=np.float32)
    weight_array = np.zeros((target_size, target_size), dtype=np.float32)

    # Calculate tile positions
    stride = tile_size - overlap
    num_tiles_y = (target_size - overlap) // stride
    num_tiles_x = (target_size - overlap) // stride

    total_tiles = num_tiles_y * num_tiles_x
    print(f"\nProcessing {total_tiles} tiles ({num_tiles_y}x{num_tiles_x})")
    print(f"Tile size: {tile_size}x{tile_size}, Overlap: {overlap}px")
    print(f"Steps per tile: {num_steps}")
    print(f"Denoising strength: {prompt_strength}")
    print(f"ControlNet strength: {controlnet_strength}")

    tile_idx = 0
    for i in range(num_tiles_y):
        for j in range(num_tiles_x):
            tile_idx += 1

            # Calculate tile boundaries
            y_start = i * stride
            x_start = j * stride
            y_end = min(y_start + tile_size, target_size)
            x_end = min(x_start + tile_size, target_size)

            # Adjust start if we're at the edge
            if y_end == target_size:
                y_start = target_size - tile_size
            if x_end == target_size:
                x_start = target_size - tile_size

            print(f"Tile {tile_idx}/{total_tiles}: [{y_start}:{y_end}, {x_start}:{x_end}]", end=' ')

            # Extract tile
            tile = img_upscaled.crop((x_start, y_start, x_end, y_end))

            # Generate with ControlNet guidance
            result_tile = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=tile,
                num_inference_steps=num_steps,
                strength=prompt_strength,
                controlnet_conditioning_scale=controlnet_strength,
                guidance_scale=7.5,
                generator=generator
            ).images[0]

            # Convert to array
            result_tile_array = np.array(result_tile)

            # Create blending weight (feathered edges)
            weight_tile = np.ones((tile_size, tile_size), dtype=np.float32)

            # Feather the edges
            if overlap > 0:
                for k in range(overlap):
                    alpha = k / overlap
                    # Top edge
                    weight_tile[k, :] *= alpha
                    # Bottom edge
                    weight_tile[-(k+1), :] *= alpha
                    # Left edge
                    weight_tile[:, k] *= alpha
                    # Right edge
                    weight_tile[:, -(k+1)] *= alpha

            # Add to result with blending
            result_array[y_start:y_end, x_start:x_end] += result_tile_array * weight_tile[:, :, np.newaxis]
            weight_array[y_start:y_end, x_start:x_end] += weight_tile

            print("done")

    # Normalize by weights
    result_array /= np.maximum(weight_array[:, :, np.newaxis], 1e-8)
    result = Image.fromarray(result_array.astype(np.uint8))

    # Save
    result.save(output_path, quality=95)
    print(f"\nSaved to: {output_path}")
    print(f"Size: {result.size}")


def main():
    parser = argparse.ArgumentParser(description='Upscale with SDXL + ControlNet Tile (Tiled)')
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--size', type=int, default=1024)
    parser.add_argument('--tile-size', type=int, default=512,
                        help='Size of each tile (smaller = finer detail, slower)')
    parser.add_argument('--overlap', type=int, default=64,
                        help='Overlap between tiles for blending')
    parser.add_argument('--class', dest='texture_class', type=str, default=None)
    parser.add_argument('--strength', type=float, default=0.35,
                        help='Denoising strength (0.3-0.5 recommended)')
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--controlnet-strength', type=float, default=0.9)
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for consistency')

    args = parser.parse_args()

    # Auto-detect class if not provided
    if args.texture_class is None:
        for key in TEXTURE_PROMPTS.keys():
            if key in args.input.lower():
                args.texture_class = key
                print(f"Auto-detected: {args.texture_class}")
                break

    upscale_with_sdxl_tiled(
        args.input,
        args.output,
        args.texture_class,
        args.size,
        args.tile_size,
        args.overlap,
        args.strength,
        args.steps,
        args.controlnet_strength,
        args.seed
    )


if __name__ == '__main__':
    main()
