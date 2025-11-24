"""
Incremental upscaling with SDXL for maximum detail preservation

Upscales in multiple steps (256→512→1024→2048→4096) with SDXL
detail enhancement at each step to accumulate fine details.
"""

import torch
from diffusers import StableDiffusionXLImg2ImgPipeline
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


def upscale_incremental(
    input_path,
    output_path,
    texture_class=None,
    target_size=4096,
    strength=0.35,
    num_steps=30,
    guidance_scale=8.0,
    seed=None,
    save_intermediate=False
):
    """
    Incrementally upscale with SDXL enhancement at each step

    Args:
        input_path: Input texture path
        output_path: Final output path
        texture_class: Texture category
        target_size: Final target size
        strength: Denoising strength per step
        num_steps: Diffusion steps per upscale
        guidance_scale: CFG scale
        seed: Random seed
        save_intermediate: Save each intermediate step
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
        generator = None

    # Get prompt
    if texture_class:
        prompt = TEXTURE_PROMPTS.get(texture_class, TEXTURE_PROMPTS['default'])
        print(f"Using prompt: {prompt}")
    else:
        prompt = TEXTURE_PROMPTS['default']

    negative_prompt = "painting, drawing, illustration, smooth, blurry, soft, low detail, watercolor, cartoon, artificial, plastic"

    # Load input
    print(f"\nLoading input: {input_path}")
    img = Image.open(input_path).convert('RGB')
    current_size = img.size[0]
    print(f"Input size: {current_size}x{current_size}")

    # Calculate upscaling steps (double each time)
    steps = []
    size = current_size
    while size < target_size:
        size *= 2
        steps.append(min(size, target_size))

    print(f"\nUpscaling path: {current_size} -> {' -> '.join(map(str, steps))}")
    print(f"Steps: {num_steps}, Strength: {strength}, Guidance: {guidance_scale}\n")

    # Incrementally upscale
    current_img = img
    for step_idx, step_size in enumerate(steps):
        print(f"Step {step_idx+1}/{len(steps)}: {current_img.size[0]} -> {step_size}x{step_size}")

        # Upscale with Lanczos
        print(f"  Upscaling with Lanczos...")
        upscaled = current_img.resize((step_size, step_size), Image.LANCZOS)

        # Add detail with SDXL
        print(f"  Adding detail with SDXL...")
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=upscaled,
            strength=strength,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            generator=generator
        ).images[0]

        # Save intermediate if requested
        if save_intermediate:
            intermediate_path = output_path.replace('.png', f'_step{step_idx+1}_{step_size}.png')
            result.save(intermediate_path, quality=95)
            print(f"  Saved intermediate: {intermediate_path}")

        current_img = result
        print(f"  Completed {step_size}x{step_size}\n")

    # Save final
    current_img.save(output_path, quality=95)
    print(f"Saved final result: {output_path}")
    print(f"Final size: {current_img.size}")


def main():
    parser = argparse.ArgumentParser(description='Incremental upscaling with SDXL')
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--size', type=int, default=4096)
    parser.add_argument('--class', dest='texture_class', type=str, default=None)
    parser.add_argument('--strength', type=float, default=0.35,
                        help='Denoising strength per step')
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--guidance', type=float, default=8.0)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--save-intermediate', action='store_true',
                        help='Save each intermediate upscaling step')

    args = parser.parse_args()

    # Auto-detect class
    if args.texture_class is None:
        for key in TEXTURE_PROMPTS.keys():
            if key in args.input.lower():
                args.texture_class = key
                print(f"Auto-detected texture class: {args.texture_class}")
                break

    upscale_incremental(
        args.input,
        args.output,
        args.texture_class,
        args.size,
        args.strength,
        args.steps,
        args.guidance,
        args.seed,
        args.save_intermediate
    )


if __name__ == '__main__':
    main()
