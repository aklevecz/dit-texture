"""
Upscale textures using SDXL + ControlNet Tile for detail enhancement

This uses Stable Diffusion XL with ControlNet Tile to add intricate
high-frequency details while preserving the texture structure.

Requires: diffusers, controlnet_aux
Install: pip install diffusers controlnet_aux accelerate
"""

import torch
from diffusers import StableDiffusionXLControlNetPipeline, ControlNetModel, AutoencoderKL
from diffusers import DDIMScheduler
from PIL import Image
import argparse
from torchvision import transforms
import torch.nn.functional as F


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


def upscale_with_sdxl_tile(
    input_path,
    output_path,
    texture_class=None,
    target_size=1024,
    prompt_strength=0.5,
    num_steps=20,
    controlnet_strength=0.8
):
    """
    Upscale using SDXL + ControlNet Tile

    Args:
        input_path: Input 256x256 texture
        output_path: Output path
        texture_class: Texture category for prompt
        target_size: Target resolution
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

    # Negative prompt
    negative_prompt = "blurry, low quality, distorted, artifacts, jpeg artifacts, watermark"

    # Generate with ControlNet guidance
    print(f"Generating detailed texture at {target_size}x{target_size}...")
    print(f"  Steps: {num_steps}")
    print(f"  Denoising strength: {prompt_strength}")
    print(f"  ControlNet strength: {controlnet_strength}")

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=img_upscaled,
        num_inference_steps=num_steps,
        strength=prompt_strength,  # How much to modify (0.3-0.6 for detail addition)
        controlnet_conditioning_scale=controlnet_strength,
        guidance_scale=7.0
    ).images[0]

    # Save
    result.save(output_path, quality=95)
    print(f"\nSaved to: {output_path}")
    print(f"Size: {result.size}")


def main():
    parser = argparse.ArgumentParser(description='Upscale with SDXL + ControlNet Tile')
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--size', type=int, default=1024)
    parser.add_argument('--class', dest='texture_class', type=str, default=None)
    parser.add_argument('--strength', type=float, default=0.4,
                        help='Denoising strength (0.3-0.6 recommended)')
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--controlnet-strength', type=float, default=0.8)

    args = parser.parse_args()

    # Auto-detect class if not provided
    if args.texture_class is None:
        for key in TEXTURE_PROMPTS.keys():
            if key in args.input.lower():
                args.texture_class = key
                print(f"Auto-detected: {args.texture_class}")
                break

    upscale_with_sdxl_tile(
        args.input,
        args.output,
        args.texture_class,
        args.size,
        args.strength,
        args.steps,
        args.controlnet_strength
    )


if __name__ == '__main__':
    main()
