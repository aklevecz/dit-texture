"""
Two-stage upscaling pipeline: SDXL (256->1024) + RealESRGAN (1024->4096)

This combines the best of both approaches:
- SDXL adds organic detail and texture enhancement
- RealESRGAN provides clean upscaling without pattern changes
"""

import torch
from diffusers import StableDiffusionXLImg2ImgPipeline
from PIL import Image
import numpy as np
import argparse
import sys
import torchvision.transforms.functional as F_vision

# Workaround for torchvision compatibility
if not hasattr(sys.modules['torchvision.transforms'], 'functional_tensor'):
    sys.modules['torchvision.transforms.functional_tensor'] = F_vision

from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer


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


def upscale_pipeline(
    input_path,
    output_path,
    texture_class=None,
    sdxl_strength=0.3,
    sdxl_steps=30,
    guidance_scale=8.0,
    seed=None,
    save_intermediate=False
):
    """
    Two-stage upscaling: SDXL (256->1024) + ESRGAN (1024->4096)

    Args:
        input_path: Input texture path (256x256)
        output_path: Final output path (4096x4096)
        texture_class: Texture category
        sdxl_strength: Denoising strength for SDXL
        sdxl_steps: Diffusion steps
        guidance_scale: CFG scale
        seed: Random seed
        save_intermediate: Save 1024 SDXL result
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"\n=== Stage 1: SDXL Enhancement (256 -> 1024) ===")

    # Load SDXL pipeline
    print("Loading SDXL pipeline...")
    sdxl_pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True
    ).to(device)

    sdxl_pipe.enable_vae_tiling()
    sdxl_pipe.enable_model_cpu_offload()

    # Seed
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
        print(f"Using seed: {seed}")
    else:
        generator = None

    # Get prompt
    if texture_class:
        prompt = TEXTURE_PROMPTS.get(texture_class, TEXTURE_PROMPTS['default'])
        print(f"Texture class: {texture_class}")
    else:
        prompt = TEXTURE_PROMPTS['default']

    negative_prompt = "painting, drawing, illustration, smooth, blurry, soft, low detail, watercolor, cartoon, artificial, plastic"

    # Load and upscale to 1024
    print(f"Loading input: {input_path}")
    img = Image.open(input_path).convert('RGB')
    print(f"Input size: {img.size}")

    img_1024 = img.resize((1024, 1024), Image.LANCZOS)
    print(f"Lanczos upscaled to: 1024x1024")

    # SDXL enhancement
    print(f"Enhancing with SDXL (strength={sdxl_strength}, steps={sdxl_steps})...")
    sdxl_result = sdxl_pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=img_1024,
        strength=sdxl_strength,
        num_inference_steps=sdxl_steps,
        guidance_scale=guidance_scale,
        generator=generator
    ).images[0]

    print(f"SDXL enhancement complete: {sdxl_result.size}")

    # Save intermediate if requested
    if save_intermediate:
        intermediate_path = output_path.replace('.png', '_sdxl_1024.png')
        sdxl_result.save(intermediate_path, quality=95)
        print(f"Saved SDXL result: {intermediate_path}")

    # Clean up SDXL pipeline to free memory
    del sdxl_pipe
    torch.cuda.empty_cache()

    print(f"\n=== Stage 2: ESRGAN Upscaling (1024 -> 4096) ===")

    # Load ESRGAN
    print("Loading RealESRGAN...")
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
    upsampler = RealESRGANer(
        scale=4,
        model_path='https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
        model=model,
        tile=256,
        tile_pad=10,
        pre_pad=0,
        half=True
    )

    # Upscale to 4096
    print("Upscaling to 4096x4096...")
    img_np = np.array(sdxl_result)
    output, _ = upsampler.enhance(img_np, outscale=4)

    # Convert to PIL and save
    result = Image.fromarray(output)
    result.save(output_path, quality=95)

    print(f"\n=== Complete ===")
    print(f"Saved final result: {output_path}")
    print(f"Final size: {result.size}")


def main():
    parser = argparse.ArgumentParser(description='SDXL + ESRGAN upscaling pipeline')
    parser.add_argument('--input', type=str, required=True, help='Input texture (256x256)')
    parser.add_argument('--output', type=str, required=True, help='Output path (4096x4096)')
    parser.add_argument('--class', dest='texture_class', type=str, default=None)
    parser.add_argument('--strength', type=float, default=0.3,
                        help='SDXL denoising strength (0.2-0.4 recommended)')
    parser.add_argument('--steps', type=int, default=30,
                        help='SDXL diffusion steps')
    parser.add_argument('--guidance', type=float, default=8.0,
                        help='SDXL guidance scale')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--save-intermediate', action='store_true',
                        help='Save 1024 SDXL result')

    args = parser.parse_args()

    # Auto-detect class
    if args.texture_class is None:
        for key in TEXTURE_PROMPTS.keys():
            if key in args.input.lower():
                args.texture_class = key
                break

    upscale_pipeline(
        args.input,
        args.output,
        args.texture_class,
        args.strength,
        args.steps,
        args.guidance,
        args.seed,
        args.save_intermediate
    )


if __name__ == '__main__':
    main()
