"""
Batch generate noise blend animations for all texture categories

This script generates animations for all 47 texture types, running them
in batches to avoid overwhelming system resources.
"""

import subprocess
import time
import os
import argparse
from pathlib import Path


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


def run_batch(textures, args):
    """Run a batch of texture generations in parallel"""
    processes = []

    for texture in textures:
        output_dir = os.path.join(args.output_base, f'noise_blend_{texture}')

        # Check if already exists
        if os.path.exists(output_dir) and not args.force:
            video_path = os.path.join(output_dir, f'{texture}_blend.mp4')
            if os.path.exists(video_path):
                print(f"Skipping {texture} (already exists)")
                continue

        cmd = [
            'python', 'noise_blend.py',
            '--checkpoint', args.checkpoint,
            '--texture', texture,
            '--num_noise_sources', str(args.num_noise_sources),
            '--frames', str(args.frames),
            '--output', output_dir,
            '--ddim_steps', str(args.ddim_steps)
        ]

        print(f"Starting: {texture}")
        proc = subprocess.Popen(cmd)
        processes.append((texture, proc))

    # Wait for all processes in this batch to complete
    for texture, proc in processes:
        proc.wait()
        if proc.returncode == 0:
            print(f"Completed: {texture}")
        else:
            print(f"Failed: {texture} (exit code {proc.returncode})")

    return len(processes)


def main():
    parser = argparse.ArgumentParser(description='Batch generate noise blend animations')
    parser.add_argument('--checkpoint', default='checkpoints/dit_texture_128_checkpoint_1.pt')
    parser.add_argument('--output_base', default='noise_blend_batch',
                        help='Base directory for all outputs')
    parser.add_argument('--batch_size', type=int, default=3,
                        help='Number of textures to generate in parallel')
    parser.add_argument('--num_noise_sources', type=int, default=5)
    parser.add_argument('--frames', type=int, default=200)
    parser.add_argument('--ddim_steps', type=int, default=100)
    parser.add_argument('--force', action='store_true',
                        help='Regenerate even if output already exists')
    parser.add_argument('--textures', nargs='+', default=None,
                        help='Specific textures to generate (default: all 47)')
    args = parser.parse_args()

    # Create output base directory
    os.makedirs(args.output_base, exist_ok=True)

    # Determine which textures to generate
    textures_to_generate = args.textures if args.textures else TEXTURE_CATEGORIES

    print("="*60)
    print("Batch Noise Blend Generation")
    print("="*60)
    print(f"Total textures: {len(textures_to_generate)}")
    print(f"Batch size: {args.batch_size}")
    print(f"Frames per texture: {args.frames}")
    print(f"Noise sources: {args.num_noise_sources}")
    print(f"Output: {args.output_base}")
    print("="*60)

    # Process in batches
    total_generated = 0
    for i in range(0, len(textures_to_generate), args.batch_size):
        batch = textures_to_generate[i:i + args.batch_size]
        batch_num = i // args.batch_size + 1
        total_batches = (len(textures_to_generate) + args.batch_size - 1) // args.batch_size

        print(f"\n{'='*60}")
        print(f"Batch {batch_num}/{total_batches}: {', '.join(batch)}")
        print(f"{'='*60}")

        generated = run_batch(batch, args)
        total_generated += generated

        print(f"\nBatch {batch_num} complete ({generated} generated)")

        # Small delay between batches
        if i + args.batch_size < len(textures_to_generate):
            print("Waiting 5 seconds before next batch...")
            time.sleep(5)

    print(f"\n{'='*60}")
    print(f"All batches complete!")
    print(f"Total generated: {total_generated}/{len(textures_to_generate)}")
    print(f"Results in: {args.output_base}")
    print(f"{'='*60}")

    # Create index of all generated videos
    print("\nCreating index...")
    index_path = os.path.join(args.output_base, 'index.txt')
    with open(index_path, 'w') as f:
        f.write("Noise Blend Animations\n")
        f.write("="*60 + "\n\n")
        for texture in textures_to_generate:
            output_dir = os.path.join(args.output_base, f'noise_blend_{texture}')
            video_path = os.path.join(output_dir, f'{texture}_blend.mp4')
            grid_path = os.path.join(output_dir, f'{texture}_blend_grid.png')

            if os.path.exists(video_path):
                f.write(f"{texture}:\n")
                f.write(f"  Video: {video_path}\n")
                if os.path.exists(grid_path):
                    f.write(f"  Grid: {grid_path}\n")
                f.write("\n")

    print(f"Index saved to: {index_path}")


if __name__ == '__main__':
    main()
