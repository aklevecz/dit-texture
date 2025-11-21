"""
Batch generate smooth interpolations with many steps
"""

import subprocess
import random
import os
from tqdm import tqdm

TEXTURE_CATEGORIES = [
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

# Curated interesting pairs
INTERESTING_PAIRS = [
    ('striped', 'dotted'),
    ('woven', 'crystalline'),
    ('cracked', 'swirly'),
    ('banded', 'grid'),
    ('honeycombed', 'polka-dotted'),
    ('braided', 'knitted'),
    ('lined', 'crosshatched'),
    ('marbled', 'veined'),
    ('spiralled', 'swirly'),
    ('pitted', 'perforated'),
    ('fibrous', 'woven'),
    ('scaly', 'bumpy'),
    ('stained', 'smeared'),
    ('pleated', 'frilly'),
    ('gauzy', 'meshed'),
    ('cobwebbed', 'meshed'),
    ('crystalline', 'honeycombed'),
    ('dotted', 'bubbly'),
    ('grooved', 'lined'),
    ('interlaced', 'woven'),
    ('lacelike', 'gauzy'),
    ('matted', 'fibrous'),
    ('paisley', 'swirly'),
    ('potholed', 'pitted'),
    ('sprinkled', 'dotted'),
    ('stratified', 'banded'),
    ('studded', 'bumpy'),
    ('wrinkled', 'cracked'),
    ('zigzagged', 'striped'),
]


def generate_interpolation(texture1, texture2, output_dir, steps=50, seed1=None, seed2=None):
    """Generate one smooth interpolation"""
    if seed1 is None:
        seed1 = random.randint(0, 10000)
    if seed2 is None:
        seed2 = random.randint(0, 10000)

    cmd = [
        'python', 'interpolate_textures.py',
        '--texture1', texture1,
        '--texture2', texture2,
        '--steps', str(steps),
        '--seed1', str(seed1),
        '--seed2', str(seed2),
        '--output', output_dir,
        '--method', 'slerp',
        '--ddim_steps', '100'
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    return result.returncode == 0


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Batch generate smooth texture interpolations')
    parser.add_argument('--count', type=int, default=10, help='Number of interpolations')
    parser.add_argument('--steps', type=int, default=50, help='Interpolation steps (30-100 recommended)')
    parser.add_argument('--mode', default='curated',
                       choices=['curated', 'random', 'variations', 'all'],
                       help='What to generate')
    parser.add_argument('--output_base', default='smooth_interpolations', help='Output directory')
    args = parser.parse_args()

    print("="*60)
    print("Batch Smooth Interpolation Generator")
    print("="*60)
    print(f"Mode: {args.mode}")
    print(f"Count: {args.count}")
    print(f"Steps per video: {args.steps}")
    print(f"Output: {args.output_base}/")
    print("="*60)

    os.makedirs(args.output_base, exist_ok=True)

    pairs_to_generate = []

    if args.mode == 'curated':
        # Use curated interesting pairs
        print("\nGenerating curated interesting combinations...")
        pairs_to_generate = INTERESTING_PAIRS[:args.count]

    elif args.mode == 'random':
        # Random pairs
        print("\nGenerating random texture pairs...")
        for _ in range(args.count):
            texture1, texture2 = random.sample(TEXTURE_CATEGORIES, 2)
            pairs_to_generate.append((texture1, texture2))

    elif args.mode == 'variations':
        # Same texture, different variations
        print("\nGenerating texture variations...")
        textures = random.sample(TEXTURE_CATEGORIES, min(args.count, len(TEXTURE_CATEGORIES)))
        for texture in textures:
            pairs_to_generate.append((texture, texture))

    elif args.mode == 'all':
        # Generate all curated pairs
        print("\nGenerating ALL curated pairs...")
        pairs_to_generate = INTERESTING_PAIRS
        print(f"Total: {len(pairs_to_generate)} pairs")

    # Generate all pairs
    print(f"\nGenerating {len(pairs_to_generate)} interpolations...\n")
    successful = 0
    failed = []

    for i, (texture1, texture2) in enumerate(tqdm(pairs_to_generate, desc='Progress')):
        output_dir = os.path.join(args.output_base, f'{i+1:03d}_{texture1}_to_{texture2}')

        # Different seeds for variations mode
        if args.mode == 'variations':
            seed1 = random.randint(0, 10000)
            seed2 = random.randint(0, 10000)
        else:
            seed1 = None
            seed2 = None

        if generate_interpolation(texture1, texture2, output_dir, args.steps, seed1, seed2):
            successful += 1
        else:
            failed.append(f"{texture1} -> {texture2}")

    print("\n" + "="*60)
    print("Complete!")
    print("="*60)
    print(f"Successful: {successful}/{len(pairs_to_generate)}")
    if failed:
        print(f"Failed: {len(failed)}")
        for pair in failed[:5]:  # Show first 5
            print(f"  - {pair}")
        if len(failed) > 5:
            print(f"  ... and {len(failed)-5} more")

    print(f"\nOutput: {args.output_base}/")
    print("\nEach folder contains:")
    print("  - texture1_to_texture2.mp4 (one-way)")
    print("  - texture1_to_texture2_loop.mp4 (seamless loop)")
    print("  - Grid and sequence images")
    print("  - Individual frames")


if __name__ == '__main__':
    main()
