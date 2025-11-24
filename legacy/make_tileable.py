"""
Make textures seamlessly tileable using edge blending
"""

import torch
from PIL import Image
import numpy as np
from pathlib import Path
from tqdm import tqdm
import os


def make_tileable(image_array, blend_width=16):
    """
    Make an image tileable by blending opposite edges

    Args:
        image_array: numpy array (H, W, C) or (H, W)
        blend_width: pixels to blend at edges

    Returns:
        tileable image array
    """
    h, w = image_array.shape[:2]
    result = image_array.copy()

    # Create blend weights (0 to 1)
    blend = np.linspace(0, 1, blend_width)

    # Blend left-right edges
    for i in range(blend_width):
        weight = blend[i]
        # Blend left edge with right edge
        result[:, i] = (1 - weight) * image_array[:, i] + weight * image_array[:, -(blend_width-i)]
        # Blend right edge with left edge
        result[:, -(i+1)] = weight * image_array[:, i] + (1 - weight) * image_array[:, -(i+1)]

    # Blend top-bottom edges
    for i in range(blend_width):
        weight = blend[i]
        # Blend top edge with bottom edge
        result[i, :] = (1 - weight) * result[i, :] + weight * result[-(blend_width-i), :]
        # Blend bottom edge with top edge
        result[-(i+1), :] = weight * result[i, :] + (1 - weight) * result[-(i+1), :]

    return result


def process_directory(input_dir, output_dir, blend_width=16):
    """Process all images in a directory"""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    image_files = list(input_path.glob('**/*.png')) + list(input_path.glob('**/*.jpg'))

    print(f"Making {len(image_files)} images tileable...")
    print(f"Blend width: {blend_width} pixels")

    for img_file in tqdm(image_files):
        # Load image
        img = Image.open(img_file).convert('RGB')
        img_array = np.array(img)

        # Make tileable
        tileable_array = make_tileable(img_array, blend_width)

        # Save
        relative_path = img_file.relative_to(input_path)
        output_file = output_path / relative_path
        output_file.parent.mkdir(parents=True, exist_ok=True)

        tileable_img = Image.fromarray(tileable_array.astype(np.uint8))
        tileable_img.save(output_file)

    print(f"Saved tileable textures to: {output_dir}")


def create_tiling_demo(image_path, output_path, tiles_x=3, tiles_y=3):
    """Create a demo showing the texture tiled"""
    img = Image.open(image_path)
    w, h = img.size

    # Create tiled image
    tiled = Image.new('RGB', (w * tiles_x, h * tiles_y))

    for y in range(tiles_y):
        for x in range(tiles_x):
            tiled.paste(img, (x * w, y * h))

    tiled.save(output_path)
    print(f"Tiling demo saved to: {output_path}")


if __name__ == '__main__':
    # Make all generated samples tileable
    input_dir = 'generated_samples'
    output_dir = 'generated_samples_tileable'

    print("="*60)
    print("Making Textures Tileable")
    print("="*60)

    process_directory(input_dir, output_dir, blend_width=16)

    # Create some tiling demos
    print("\nCreating tiling demos...")
    demo_dir = os.path.join(output_dir, 'tiling_demos')
    os.makedirs(demo_dir, exist_ok=True)

    # Demo a few textures
    texture_examples = ['banded', 'dotted', 'striped', 'woven', 'cracked']

    for texture in texture_examples:
        texture_dir = os.path.join(output_dir, texture)
        if os.path.exists(texture_dir):
            first_image = os.path.join(texture_dir, f'{texture}_000.png')
            if os.path.exists(first_image):
                demo_path = os.path.join(demo_dir, f'{texture}_tiled_3x3.png')
                create_tiling_demo(first_image, demo_path, tiles_x=3, tiles_y=3)

    print("\n" + "="*60)
    print("Done! Check the tiling_demos/ folder to see seamless tiling")
    print("="*60)
