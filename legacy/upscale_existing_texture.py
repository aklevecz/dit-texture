"""
Upscale existing 256x256 textures with detail injection

Takes a generated 256x256 texture and upscales it with added detail
"""

import torch
from torchvision.utils import save_image
from PIL import Image
import torchvision.transforms as transforms
import torch.nn.functional as F
import argparse
import os
import random

CATEGORIES = [
    'banded', 'blotchy', 'braided', 'bubbly', 'bumpy', 'chequered',
    'cobwebbed', 'cracked', 'crosshatched', 'crystalline', 'dotted',
    'fibrous', 'flecked', 'freckled', 'frilly', 'gauzy', 'grid',
    'grooved', 'honeycombed', 'interlaced', 'knitted', 'lacelike',
    'lined', 'marbled', 'matted', 'meshed', 'paisley', 'perforated',
    'pitted', 'pleated', 'polka-dotted', 'porous', 'potholed',
    'scaly', 'smeared', 'spiralled', 'sprinkled', 'stained',
    'stratified', 'striped', 'studded', 'swirly', 'veined',
    'waffled', 'woven', 'wrinkled', 'zigzagged'
]


def extract_high_freq(image, kernel_size=5):
    """Extract high-frequency details"""
    # Gaussian blur for low-freq
    low_freq = F.avg_pool2d(image, kernel_size=kernel_size, stride=1, padding=kernel_size//2)
    # High-freq = original - low-freq
    high_freq = image - low_freq
    return high_freq


def load_dtd_samples(category, num_samples=10):
    """Load DTD samples for detail extraction"""
    dtd_path = 'dtd/images'
    category_path = os.path.join(dtd_path, category)

    if not os.path.exists(category_path):
        return None

    files = [f for f in os.listdir(category_path) if f.endswith('.jpg')]
    if len(files) == 0:
        return None

    sampled_files = random.sample(files, min(num_samples, len(files)))

    images = []
    for f in sampled_files:
        img = Image.open(os.path.join(category_path, f)).convert('RGB')
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(256),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        images.append(transform(img))

    return torch.stack(images)


def upscale_with_detail(input_path, output_path, target_size=512, detail_strength=0.5, texture_class=None):
    """
    Upscale 256x256 texture to higher resolution with detail injection

    Method:
    1. Load 256x256 input
    2. Upscale with bicubic to target size
    3. Extract high-freq from DTD samples
    4. Resize high-freq to target size
    5. Add to upscaled image
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load input image
    print(f"Loading: {input_path}")
    img = Image.open(input_path).convert('RGB')

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    img_tensor = transform(img).unsqueeze(0).to(device)

    print(f"Original size: {img_tensor.shape[-2:]} ")

    # Upscale with bicubic
    upscaled = F.interpolate(img_tensor, size=(target_size, target_size), mode='bicubic', align_corners=False)
    print(f"Upscaled to: {target_size}x{target_size}")

    # Load DTD samples for high-frequency detail
    if texture_class:
        print(f"Loading DTD samples for '{texture_class}'...")
        dtd_samples = load_dtd_samples(texture_class, num_samples=10)

        if dtd_samples is not None:
            dtd_samples = dtd_samples.to(device)

            # Extract high-frequency from each sample
            high_freqs = []
            for sample in dtd_samples:
                hf = extract_high_freq(sample.unsqueeze(0), kernel_size=3)
                high_freqs.append(hf)

            # Average high-frequency patterns
            avg_high_freq = torch.stack(high_freqs).mean(dim=0)

            # Upscale high-freq pattern to target size
            high_freq_detail = F.interpolate(avg_high_freq, size=(target_size, target_size), mode='bilinear', align_corners=False)

            print(f"Injecting high-frequency details (strength: {detail_strength})...")

            # Add detail to upscaled image
            result = upscaled + detail_strength * high_freq_detail
            result = torch.clamp(result, -1, 1)

            print(f"Detail injection complete!")
        else:
            print("DTD samples not found, using basic upscale")
            result = upscaled
    else:
        print("No texture class specified, using basic upscale")
        result = upscaled

    # Save
    result = (result + 1) / 2  # Denormalize to [0, 1]
    save_image(result[0], output_path)
    print(f"Saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Upscale existing 256x256 texture with detail')
    parser.add_argument('--input', type=str, required=True, help='Path to 256x256 texture')
    parser.add_argument('--output', type=str, required=True, help='Output path')
    parser.add_argument('--size', type=int, default=1024, help='Target size')
    parser.add_argument('--detail-strength', type=float, default=0.3, help='Detail injection strength')
    parser.add_argument('--class', dest='texture_class', type=str, default=None,
                        help='Texture class (auto-detect from path if not provided)')

    args = parser.parse_args()

    # Auto-detect class from path
    if args.texture_class is None:
        for cat in CATEGORIES:
            if cat in args.input:
                args.texture_class = cat
                print(f"Auto-detected texture class: {args.texture_class}")
                break

    upscale_with_detail(
        args.input,
        args.output,
        args.size,
        args.detail_strength,
        args.texture_class
    )


if __name__ == '__main__':
    main()
