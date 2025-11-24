"""
Upscale textures using various methods
"""

from PIL import Image
import numpy as np
from pathlib import Path
from tqdm import tqdm
import os


def upscale_nearest(img, scale=2):
    """Nearest neighbor - fast, pixelated"""
    w, h = img.size
    return img.resize((w * scale, h * scale), Image.NEAREST)


def upscale_bilinear(img, scale=2):
    """Bilinear - smooth but blurry"""
    w, h = img.size
    return img.resize((w * scale, h * scale), Image.BILINEAR)


def upscale_bicubic(img, scale=2):
    """Bicubic - good quality, slight blur"""
    w, h = img.size
    return img.resize((w * scale, h * scale), Image.BICUBIC)


def upscale_lanczos(img, scale=2):
    """Lanczos - best quality traditional method"""
    w, h = img.size
    return img.resize((w * scale, h * scale), Image.LANCZOS)


def process_directory(input_dir, output_dir, scale=2, method='lanczos'):
    """Upscale all images in directory"""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    methods = {
        'nearest': upscale_nearest,
        'bilinear': upscale_bilinear,
        'bicubic': upscale_bicubic,
        'lanczos': upscale_lanczos,
    }

    upscale_fn = methods.get(method, upscale_lanczos)

    image_files = list(input_path.glob('**/*.png')) + list(input_path.glob('**/*.jpg'))

    print(f"Upscaling {len(image_files)} images...")
    print(f"Scale: {scale}x")
    print(f"Method: {method}")

    for img_file in tqdm(image_files):
        # Load
        img = Image.open(img_file).convert('RGB')
        original_size = img.size

        # Upscale
        upscaled = upscale_fn(img, scale)

        # Save
        relative_path = img_file.relative_to(input_path)
        output_file = output_path / relative_path
        output_file.parent.mkdir(parents=True, exist_ok=True)

        upscaled.save(output_file, quality=95)

    print(f"\nUpscaled from {original_size[0]}x{original_size[1]} to {upscaled.size[0]}x{upscaled.size[1]}")
    print(f"Saved to: {output_dir}")


def create_comparison(image_path, output_path, scale=2):
    """Create side-by-side comparison of upscaling methods"""
    img = Image.open(image_path).convert('RGB')

    methods = ['nearest', 'bilinear', 'bicubic', 'lanczos']
    upscaled_images = []

    for method in methods:
        if method == 'nearest':
            upscaled = upscale_nearest(img, scale)
        elif method == 'bilinear':
            upscaled = upscale_bilinear(img, scale)
        elif method == 'bicubic':
            upscaled = upscale_bicubic(img, scale)
        else:  # lanczos
            upscaled = upscale_lanczos(img, scale)
        upscaled_images.append(upscaled)

    # Create 2x2 comparison
    w, h = upscaled_images[0].size
    comparison = Image.new('RGB', (w * 2, h * 2))

    comparison.paste(upscaled_images[0], (0, 0))      # nearest
    comparison.paste(upscaled_images[1], (w, 0))      # bilinear
    comparison.paste(upscaled_images[2], (0, h))      # bicubic
    comparison.paste(upscaled_images[3], (w, h))      # lanczos

    comparison.save(output_path)
    print(f"Comparison saved: {output_path}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Upscale textures')
    parser.add_argument('--input', default='generated_samples', help='Input directory')
    parser.add_argument('--output', default='generated_samples_upscaled', help='Output directory')
    parser.add_argument('--scale', type=int, default=2, help='Upscale factor (2, 4, 8)')
    parser.add_argument('--method', default='lanczos', choices=['nearest', 'bilinear', 'bicubic', 'lanczos'])
    args = parser.parse_args()

    print("="*60)
    print("Texture Upscaling")
    print("="*60)

    process_directory(args.input, args.output, args.scale, args.method)

    # Create comparison demo
    print("\nCreating upscaling method comparison...")
    demo_dir = os.path.join(args.output, 'comparison_demos')
    os.makedirs(demo_dir, exist_ok=True)

    # Find a sample texture
    for texture in ['banded', 'dotted', 'striped']:
        texture_path = os.path.join(args.input, texture, f'{texture}_000.png')
        if os.path.exists(texture_path):
            comparison_path = os.path.join(demo_dir, f'{texture}_methods_comparison.png')
            create_comparison(texture_path, comparison_path, args.scale)
            break

    print("\n" + "="*60)
    print("Done!")
    print("="*60)
    print("\nRecommendations:")
    print("  - For 2x: Use 'lanczos' (best quality)")
    print("  - For 4x+: Consider running 2x twice")
    print("  - For pixel art look: Use 'nearest'")
