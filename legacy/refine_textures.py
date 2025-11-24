"""
Refine existing textures by downscaling and re-upscaling through SDXL pipeline

This adds sharpness and detail by:
1. Downscale 4K → 1024 (preserves structure)
2. SDXL enhancement at 1024 (adds detail)
3. ESRGAN upscale to 4096 (sharpens)
"""

import torch
from PIL import Image
import argparse
from pathlib import Path
from tqdm import tqdm
import sys

# Fix torchvision import issue
import torchvision.transforms.functional as F_vision
if not hasattr(sys.modules['torchvision.transforms'], 'functional_tensor'):
    sys.modules['torchvision.transforms.functional_tensor'] = F_vision

from diffusers import StableDiffusionXLImg2ImgPipeline, AutoencoderKL
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer


TEXTURE_PROMPTS = {
    'crystalline': 'crystalline texture, sharp crystal facets, mineral surface, high detail',
    'woven': 'woven fabric texture, interlaced threads, textile pattern',
    'striped': 'striped pattern, parallel lines, regular bands',
    'banded': 'banded texture, horizontal stripes, layered pattern',
    'marbled': 'marbled texture, swirling patterns, veined surface',
    'dotted': 'dotted texture, regular spots, stippled pattern',
    'bumpy': 'bumpy surface texture, raised irregularities, rough texture',
    'honeycombed': 'honeycomb texture, hexagonal cells, cellular pattern',
    'scaly': 'scaly texture, overlapping scales, reptilian surface',
    'knitted': 'knitted fabric texture, interlocking loops, yarn pattern'
}


def downscale_image(image_path, target_size=1024):
    """Downscale image to target size using high-quality Lanczos"""
    img = Image.open(image_path)

    if img.size[0] <= target_size:
        print(f"Image already {img.size[0]}px, skipping downscale")
        return img

    img = img.resize((target_size, target_size), Image.LANCZOS)
    return img


def enhance_with_sdxl(image, texture_class, strength=0.3, steps=30, guidance=8.0, seed=None):
    """Enhance texture with SDXL"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load VAE
    vae = AutoencoderKL.from_pretrained(
        "madebyollin/sdxl-vae-fp16-fix",
        torch_dtype=torch.float16
    )

    # Load SDXL pipeline
    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        vae=vae,
        torch_dtype=torch.float16,
        variant="fp16"
    ).to(device)

    pipe.enable_vae_tiling()

    # Get prompt
    prompt = TEXTURE_PROMPTS.get(texture_class, f'{texture_class} texture')

    # Set seed
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
    else:
        generator = None

    # Generate
    result = pipe(
        prompt=prompt,
        image=image,
        strength=strength,
        guidance_scale=guidance,
        num_inference_steps=steps,
        generator=generator
    ).images[0]

    # Cleanup
    del pipe
    del vae
    torch.cuda.empty_cache()

    return result


def upscale_with_esrgan(image, tile_size=256):
    """Upscale with RealESRGAN 4x"""
    import sys
    import torchvision.transforms.functional as F_vision
    if not hasattr(sys.modules['torchvision.transforms'], 'functional_tensor'):
        sys.modules['torchvision.transforms.functional_tensor'] = F_vision

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
    upsampler = RealESRGANer(
        scale=4,
        model_path='https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
        model=model,
        tile=tile_size,
        tile_pad=10,
        pre_pad=0,
        half=True,
        device=device
    )

    # Convert PIL to numpy
    import numpy as np
    img_np = np.array(image)

    # Upscale
    output, _ = upsampler.enhance(img_np, outscale=4)

    # Convert back to PIL
    result = Image.fromarray(output)

    # Cleanup
    del upsampler
    del model
    torch.cuda.empty_cache()

    return result


def refine_texture(
    input_path,
    output_path,
    texture_class,
    downscale_size=1024,
    sdxl_strength=0.3,
    sdxl_steps=30,
    guidance_scale=8.0,
    seed=None
):
    """Full refinement pipeline"""
    print(f"\nRefining {input_path}")

    # Step 1: Downscale
    print(f"  1. Downscaling to {downscale_size}...")
    img_1024 = downscale_image(input_path, downscale_size)

    # Step 2: SDXL enhancement
    print(f"  2. SDXL enhancement (strength={sdxl_strength})...")
    img_enhanced = enhance_with_sdxl(
        img_1024, texture_class, sdxl_strength, sdxl_steps, guidance_scale, seed
    )

    # Step 3: ESRGAN upscale
    print(f"  3. ESRGAN upscale to 4096...")
    img_4096 = upscale_with_esrgan(img_enhanced, tile_size=256)

    # Save
    img_4096.save(output_path)
    print(f"  ✓ Saved to {output_path}")

    return img_4096


def main():
    parser = argparse.ArgumentParser(description='Refine textures via downscale + re-upscale')
    parser.add_argument('--input', type=str, required=True, help='Input image or directory')
    parser.add_argument('--output', type=str, required=True, help='Output path')
    parser.add_argument('--class', dest='texture_class', type=str, required=True,
                        help='Texture class name')
    parser.add_argument('--downscale', type=int, default=1024, help='Intermediate size')
    parser.add_argument('--strength', type=float, default=0.3, help='SDXL strength')
    parser.add_argument('--steps', type=int, default=30, help='SDXL steps')
    parser.add_argument('--guidance', type=float, default=8.0, help='Guidance scale')
    parser.add_argument('--seed', type=int, default=None, help='Random seed')

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if input_path.is_file():
        # Single file
        refine_texture(
            input_path,
            output_path,
            args.texture_class,
            args.downscale,
            args.strength,
            args.steps,
            args.guidance,
            args.seed
        )
    else:
        print(f"Error: {input_path} not found")
        return

    print("\nRefinement complete!")


if __name__ == '__main__':
    main()
