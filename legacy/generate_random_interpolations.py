"""
Generate many random texture interpolations
"""

import subprocess
import random
import os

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


def generate_interpolation(texture1, texture2, output_dir, steps=20, seed1=None, seed2=None):
    """Generate one interpolation"""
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
        '--method', 'slerp'
    ]

    print(f"\nGenerating: {texture1} -> {texture2}")
    print(f"  Seeds: {seed1}, {seed2}")

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode == 0:
        print(f"  ✓ Success")
        return True
    else:
        print(f"  ✗ Failed")
        print(result.stderr)
        return False


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Generate random texture interpolations')
    parser.add_argument('--count', type=int, default=10, help='Number of interpolations to generate')
    parser.add_argument('--steps', type=int, default=20, help='Steps per interpolation')
    parser.add_argument('--mode', default='random', choices=['random', 'combinations', 'variations'],
                       help='Generation mode')
    parser.add_argument('--output_base', default='interpolation_results', help='Base output directory')
    args = parser.parse_args()

    print("="*60)
    print("Random Texture Interpolation Generator")
    print("="*60)
    print(f"Mode: {args.mode}")
    print(f"Count: {args.count}")
    print(f"Steps per interpolation: {args.steps}")
    print("="*60)

    os.makedirs(args.output_base, exist_ok=True)
    successful = 0

    if args.mode == 'random':
        # Completely random pairs
        print("\nGenerating random texture pairs...\n")
        for i in range(args.count):
            texture1, texture2 = random.sample(TEXTURE_CATEGORIES, 2)
            output_dir = os.path.join(args.output_base, f'{i+1:03d}_{texture1}_to_{texture2}')

            if generate_interpolation(texture1, texture2, output_dir, args.steps):
                successful += 1

    elif args.mode == 'combinations':
        # Interesting predefined combinations
        print("\nGenerating interesting texture combinations...\n")
        interesting_pairs = [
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
        ]

        # Take first 'count' or all if count is larger
        pairs_to_generate = interesting_pairs[:min(args.count, len(interesting_pairs))]

        for i, (texture1, texture2) in enumerate(pairs_to_generate):
            output_dir = os.path.join(args.output_base, f'{i+1:03d}_{texture1}_to_{texture2}')

            if generate_interpolation(texture1, texture2, output_dir, args.steps):
                successful += 1

    elif args.mode == 'variations':
        # Same texture type, different variations
        print("\nGenerating variations of same texture types...\n")

        # Pick random textures
        textures = random.sample(TEXTURE_CATEGORIES, min(args.count, len(TEXTURE_CATEGORIES)))

        for i, texture in enumerate(textures):
            # Same texture, different seeds = different variations
            seed1 = random.randint(0, 10000)
            seed2 = random.randint(0, 10000)

            output_dir = os.path.join(args.output_base, f'{i+1:03d}_{texture}_variation')

            if generate_interpolation(texture, texture, output_dir, args.steps, seed1, seed2):
                successful += 1

    print("\n" + "="*60)
    print("Complete!")
    print("="*60)
    print(f"Successful: {successful}/{args.count}")
    print(f"Output directory: {args.output_base}")
    print("\nEach subdirectory contains:")
    print("  - MP4 video")
    print("  - Looping MP4 video")
    print("  - Grid image")
    print("  - Individual frames")


if __name__ == '__main__':
    main()
