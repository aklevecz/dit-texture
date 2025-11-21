"""
Proper texture upscaling using SDXL img2img with tiling

This uses SDXL's img2img pipeline with VAE tiling to add fine organic detail
to upscaled textures while preserving the original structure.

Requires: diffusers
"""

import torch
from diffusers import StableDiffusionXLImg2ImgPipeline, AutoencoderKL
from PIL import Image
import argparse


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


def get_texture_prompt(texture_class):
    """Get appropriate prompt for texture class"""
    return TEXTURE_PROMPTS.get(texture_class, TEXTURE_PROMPTS['default'])


def upscale_texture_sdxl(
    input_path,
    output_path,
    texture_class=None,
    target_size=1024,
    strength=0.35,
    num_steps=30,
    guidance_scale=7.5,
    seed=None
):
    """
    Upscale texture using SDXL img2img with VAE tiling

    Args:
        input_path: Input 256x256 texture
        output_path: Output path
        texture_class: Texture category for prompt
        target_size: Target resolution
        strength: Denoising strength (0.2-0.4 for subtle detail, 0.4-0.6 for aggressive)
        num_steps: Number of diffusion steps
        guidance_scale: CFG scale
        seed: Random seed for reproducibility
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Loading SDXL img2img pipeline...")

    # Load SDXL img2img pipeline
    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True
    ).to(device)

    # Enable VAE tiling for memory efficiency with large images
    pipe.enable_vae_tiling()
    pipe.enable_model_cpu_offload()

    print("Pipeline loaded!")

    # Set seed if provided
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
        print(f"Using seed: {seed}")
    else:
        generator = None

    # Load and upscale input with high-quality interpolation
    print(f"Loading input: {input_path}")
    img = Image.open(input_path).convert('RGB')
    print(f"Input size: {img.size}")

    # Upscale with Lanczos (high-quality interpolation)
    img_upscaled = img.resize((target_size, target_size), Image.LANCZOS)
    print(f"Upscaled to: {img_upscaled.size}")

    # Get texture-specific prompt
    if texture_class:
        prompt = get_texture_prompt(texture_class)
        print(f"Using prompt: {prompt}")
    else:
        prompt = TEXTURE_PROMPTS['default']

    # Negative prompt to avoid painting/smooth look
    negative_prompt = "painting, drawing, illustration, smooth, blurry, soft, low detail, watercolor, cartoon, artificial, plastic, rendered, 3d"

    # Generate detailed texture
    print(f"\nGenerating detailed texture at {target_size}x{target_size}...")
    print(f"  Steps: {num_steps}")
    print(f"  Strength: {strength} (0=no change, 1=full regeneration)")
    print(f"  Guidance scale: {guidance_scale}")

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=img_upscaled,
        strength=strength,
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale,
        generator=generator
    ).images[0]

    # Save
    result.save(output_path, quality=95)
    print(f"\nSaved to: {output_path}")
    print(f"Size: {result.size}")


def main():
    parser = argparse.ArgumentParser(description='Upscale textures with SDXL img2img')
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--size', type=int, default=1024)
    parser.add_argument('--class', dest='texture_class', type=str, default=None)
    parser.add_argument('--strength', type=float, default=0.35,
                        help='Denoising strength: 0.2-0.3=subtle, 0.3-0.4=moderate, 0.4-0.6=aggressive')
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--guidance', type=float, default=7.5)
    parser.add_argument('--seed', type=int, default=None)

    args = parser.parse_args()

    # Auto-detect class if not provided
    if args.texture_class is None:
        for key in TEXTURE_PROMPTS.keys():
            if key in args.input.lower():
                args.texture_class = key
                print(f"Auto-detected texture class: {args.texture_class}")
                break

    upscale_texture_sdxl(
        args.input,
        args.output,
        args.texture_class,
        args.size,
        args.strength,
        args.steps,
        args.guidance,
        args.seed
    )


if __name__ == '__main__':
    main()
