"""
Generate examples of all interpolation curves with multiple texture pairs

Creates a showcase showing how different curves affect the transition
"""

import subprocess
import os
from tqdm import tqdm


# All available curves
CURVES = [
    'linear',
    'ease_in_out',
    'ease_in_out_cubic',
    'overshoot',
    'bounce',
    'wave',
    'elastic',
    'exponential',
    'logarithmic',
    'offset',
]

# Interesting texture pairs to showcase
SHOWCASE_PAIRS = [
    ('striped', 'dotted'),
    ('woven', 'crystalline'),
    ('cracked', 'swirly'),
    ('marbled', 'veined'),
    ('banded', 'grid'),
    ('fibrous', 'meshed'),
]


def generate_curve_example(texture1, texture2, curve, output_dir, steps=50):
    """Generate one curve example"""
    cmd = [
        'python', 'dynamic_interpolation.py',
        '--texture1', texture1,
        '--texture2', texture2,
        '--curve', curve,
        '--steps', str(steps),
        '--output', output_dir,
        '--ddim_steps', '100'
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Showcase all interpolation curves')
    parser.add_argument('--mode', default='all_curves',
                       choices=['all_curves', 'all_pairs', 'matrix'],
                       help='What to generate')
    parser.add_argument('--steps', type=int, default=50, help='Steps per interpolation')
    parser.add_argument('--output_base', default='curve_showcase', help='Output directory')
    args = parser.parse_args()

    print("="*60)
    print("Interpolation Curve Showcase Generator")
    print("="*60)
    print(f"Mode: {args.mode}")
    print(f"Steps: {args.steps}")
    print("="*60)

    os.makedirs(args.output_base, exist_ok=True)

    if args.mode == 'all_curves':
        # Generate one texture pair with all curve types
        texture1, texture2 = SHOWCASE_PAIRS[0]
        print(f"\nGenerating {texture1} -> {texture2} with all {len(CURVES)} curves...\n")

        for i, curve in enumerate(tqdm(CURVES, desc='Curves')):
            output_dir = os.path.join(args.output_base, f'{i+1:02d}_{curve}_{texture1}_to_{texture2}')
            generate_curve_example(texture1, texture2, curve, output_dir, args.steps)

        print(f"\n✓ Generated {len(CURVES)} videos showing different curves")
        print(f"\nCompare these to see which curve style you like best:")
        for curve in CURVES:
            print(f"  - {curve}")

    elif args.mode == 'all_pairs':
        # Generate all texture pairs with best curve
        print(f"\nGenerating {len(SHOWCASE_PAIRS)} texture pairs with 'elastic' curve...\n")

        for i, (texture1, texture2) in enumerate(tqdm(SHOWCASE_PAIRS, desc='Pairs')):
            output_dir = os.path.join(args.output_base, f'{i+1:02d}_{texture1}_to_{texture2}_elastic')
            generate_curve_example(texture1, texture2, 'elastic', output_dir, args.steps)

        print(f"\n✓ Generated {len(SHOWCASE_PAIRS)} videos with elastic curve")

    elif args.mode == 'matrix':
        # Generate matrix: multiple pairs × multiple curves
        print(f"\nGenerating FULL MATRIX: {len(SHOWCASE_PAIRS)} pairs × {len(CURVES)} curves")
        print(f"Total: {len(SHOWCASE_PAIRS) * len(CURVES)} videos\n")

        # Use subset of curves for sanity
        key_curves = ['linear', 'ease_in_out', 'elastic', 'wave', 'offset', 'exponential']

        total = len(SHOWCASE_PAIRS) * len(key_curves)
        count = 0

        for pair_idx, (texture1, texture2) in enumerate(SHOWCASE_PAIRS):
            for curve_idx, curve in enumerate(key_curves):
                count += 1
                print(f"\n[{count}/{total}] {texture1} -> {texture2} ({curve})")

                output_dir = os.path.join(
                    args.output_base,
                    f'{pair_idx+1:02d}_{texture1}_to_{texture2}',
                    f'{curve}'
                )

                generate_curve_example(texture1, texture2, curve, output_dir, args.steps)

        print(f"\n✓ Generated {total} videos")

    print("\n" + "="*60)
    print("Complete!")
    print("="*60)
    print(f"Output: {args.output_base}/")
    print("\nRecommended curves based on style:")
    print("  - elastic:      Organic, bouncy mutation")
    print("  - wave:         Smooth wavy transition")
    print("  - offset:       Lead-lag effect (interesting!)")
    print("  - overshoot:    Energetic, overshoots then settles")
    print("  - exponential:  Slow build, fast change")
    print("  - ease_in_out:  Classic smooth transition")


if __name__ == '__main__':
    main()
