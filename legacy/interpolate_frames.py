"""
Frame Interpolation for Texture Animations

Takes an existing sequence of frames and interpolates between them
to create smoother animations with more frames.
"""

import torch
from PIL import Image
import os
from tqdm import tqdm
import argparse
import torchvision.transforms as T
from torchvision.utils import save_image
import subprocess


def load_frame(path):
    """Load a frame and convert to tensor"""
    img = Image.open(path)
    return T.ToTensor()(img)


def interpolate_frames(frame1, frame2, num_steps):
    """
    Linear interpolation between two frames

    Args:
        frame1: First frame tensor (C, H, W)
        frame2: Second frame tensor (C, H, W)
        num_steps: Number of intermediate frames to generate

    Returns:
        List of interpolated frames (including endpoints)
    """
    frames = [frame1]

    for i in range(1, num_steps):
        alpha = i / num_steps
        interpolated = (1 - alpha) * frame1 + alpha * frame2
        frames.append(interpolated)

    frames.append(frame2)
    return frames


def main():
    parser = argparse.ArgumentParser(description='Interpolate frames for smoother animation')
    parser.add_argument('--input_dir', required=True, help='Directory containing input frames')
    parser.add_argument('--output_dir', required=True, help='Directory for interpolated frames')
    parser.add_argument('--interp_steps', type=int, default=4, help='Number of intermediate frames between each pair')
    parser.add_argument('--pattern', default='frame_{:04d}.png', help='Frame filename pattern')
    parser.add_argument('--fps', type=int, default=30, help='Output video framerate')
    args = parser.parse_args()

    print("="*60)
    print("Frame Interpolation")
    print("="*60)

    # Find all input frames
    frame_files = sorted([f for f in os.listdir(args.input_dir) if f.startswith('frame_') and f.endswith('.png')])
    num_input_frames = len(frame_files)

    print(f"\nInput frames: {num_input_frames}")
    print(f"Interpolation steps: {args.interp_steps}")
    print(f"Output frames: {num_input_frames + (num_input_frames - 1) * args.interp_steps}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load first frame to get dimensions
    first_frame = load_frame(os.path.join(args.input_dir, frame_files[0]))

    print(f"\nInterpolating frames...")

    output_idx = 0

    for i in tqdm(range(num_input_frames - 1)):
        # Load consecutive frames
        frame1_path = os.path.join(args.input_dir, frame_files[i])
        frame2_path = os.path.join(args.input_dir, frame_files[i + 1])

        frame1 = load_frame(frame1_path)
        frame2 = load_frame(frame2_path)

        # Interpolate
        interpolated = interpolate_frames(frame1, frame2, args.interp_steps)

        # Save all but the last frame (to avoid duplicates)
        for frame in interpolated[:-1]:
            output_path = os.path.join(args.output_dir, args.pattern.format(output_idx))
            save_image(frame, output_path)
            output_idx += 1

    # Save the very last frame
    last_frame = load_frame(os.path.join(args.input_dir, frame_files[-1]))
    output_path = os.path.join(args.output_dir, args.pattern.format(output_idx))
    save_image(last_frame, output_path)

    print(f"\nSaved {output_idx + 1} interpolated frames")

    # Create video
    print("\nCreating video...")
    try:
        video_path = os.path.join(args.output_dir, 'interpolated.mp4')
        cmd = [
            'ffmpeg', '-y', '-framerate', str(args.fps),
            '-i', os.path.join(args.output_dir, args.pattern),
            '-vf', f'fps={args.fps},format=yuv420p',
            '-c:v', 'libx264', '-crf', '18',
            video_path
        ]
        subprocess.run(cmd, capture_output=True)
        print(f"Video saved: {video_path}")
    except Exception as e:
        print(f"Could not create video: {e}")

    print("\nInterpolation complete!")


if __name__ == '__main__':
    main()
