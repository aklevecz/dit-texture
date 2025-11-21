"""
Upscale generated texture dataset using Real-ESRGAN
"""

import os
import cv2
import torch
from tqdm import tqdm
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer


def main():
    # Configuration
    input_dir = 'generated_dataset_rope_256'
    output_dir = 'generated_dataset_rope_1024_upscaled'
    model_name = 'RealESRGAN_x4plus'  # 4x upscaling: 256 -> 1024
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Device: {device}")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Upscaling: 256x256 -> 1024x1024 (4x)")

    # Create ESRGAN model
    print("\nLoading Real-ESRGAN model...")
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)

    upsampler = RealESRGANer(
        scale=4,
        model_path=f'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/{model_name}.pth',
        model=model,
        tile=256,  # Process in tiles to save memory
        tile_pad=10,
        pre_pad=0,
        half=True if device.type == 'cuda' else False,
        device=device
    )

    print("Model loaded successfully!")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Get all texture categories
    categories = [d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))]

    print(f"\n{'='*60}")
    print(f"Upscaling images for {len(categories)} categories")
    print(f"{'='*60}\n")

    total_images = 0
    for category in categories:
        category_input_dir = os.path.join(input_dir, category)
        category_output_dir = os.path.join(output_dir, category)
        os.makedirs(category_output_dir, exist_ok=True)

        image_files = [f for f in os.listdir(category_input_dir) if f.endswith('.png')]
        total_images += len(image_files)

        for img_file in tqdm(image_files, desc=f'{category}'):
            input_path = os.path.join(category_input_dir, img_file)
            output_path = os.path.join(category_output_dir, img_file)

            # Read image
            img = cv2.imread(input_path, cv2.IMREAD_COLOR)

            # Upscale
            try:
                output, _ = upsampler.enhance(img, outscale=4)

                # Save
                cv2.imwrite(output_path, output)
            except Exception as e:
                print(f"\nError processing {input_path}: {e}")
                continue

    print(f"\n{'='*60}")
    print("Upscaling complete!")
    print(f"Total images upscaled: {total_images}")
    print(f"Output directory: {output_dir}")
    print(f"Resolution: 1024x1024")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
