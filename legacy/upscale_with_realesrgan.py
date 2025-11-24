"""
Upscale textures using Real-ESRGAN for sharp, detailed results

Real-ESRGAN is specifically designed for upscaling with fine detail preservation.

Requires: basicsr, facexlib, gfpgan, realesrgan
Install: pip install realesrgan
"""

from PIL import Image
import argparse
import numpy as np
import torch

# Workaround for torchvision compatibility issue
import sys
import torchvision.transforms.functional as F_vision
if not hasattr(sys.modules['torchvision.transforms'], 'functional_tensor'):
    sys.modules['torchvision.transforms.functional_tensor'] = F_vision

from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer


def upscale_with_realesrgan(
    input_path,
    output_path,
    scale=4,
    model_name='RealESRGAN_x4plus'
):
    """
    Upscale using Real-ESRGAN

    Args:
        input_path: Input texture path
        output_path: Output path
        scale: Upscale factor (2 or 4)
        model_name: Model to use ('RealESRGAN_x4plus', 'RealESRGAN_x2plus')
    """
    print(f"Loading Real-ESRGAN model: {model_name}")

    # Determine model architecture
    if 'x4' in model_name:
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
        netscale = 4
    else:
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)
        netscale = 2

    # Initialize upsampler
    upsampler = RealESRGANer(
        scale=netscale,
        model_path=f'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/{model_name}.pth',
        model=model,
        tile=256,  # Process in tiles to avoid OOM
        tile_pad=10,
        pre_pad=0,
        half=True  # Use fp16 for speed
    )

    print(f"Loading input: {input_path}")
    img = Image.open(input_path).convert('RGB')
    img_np = np.array(img)

    print(f"Upscaling from {img.size} to {scale}x...")
    output, _ = upsampler.enhance(img_np, outscale=scale)

    # Convert back to PIL
    result = Image.fromarray(output)

    # Save
    result.save(output_path, quality=95)
    print(f"Saved to: {output_path}")
    print(f"Final size: {result.size}")


def main():
    parser = argparse.ArgumentParser(description='Upscale with Real-ESRGAN')
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--scale', type=int, default=4, choices=[2, 4])
    parser.add_argument('--model', type=str, default='RealESRGAN_x4plus',
                        choices=['RealESRGAN_x4plus', 'RealESRGAN_x2plus'])

    args = parser.parse_args()

    upscale_with_realesrgan(
        args.input,
        args.output,
        args.scale,
        args.model
    )


if __name__ == '__main__':
    main()
