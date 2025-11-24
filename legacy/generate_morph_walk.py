"""
Random walk through latent space for texture morphing

Instead of interpolating between two fixed points, this generates a smooth
random walk through the noise space, creating organic transitions.
"""

import torch
from torchvision.utils import save_image
from tqdm import tqdm
import os
import argparse
import numpy as np

from dit_texture_rope import DiT_Texture_RoPE, GaussianDiffusion


def slerp(v1, v2, t):
    """Spherical linear interpolation"""
    v1_norm = v1 / torch.norm(v1)
    v2_norm = v2 / torch.norm(v2)
    dot = torch.sum(v1_norm * v2_norm)
    dot = torch.clamp(dot, -1.0, 1.0)
    theta = torch.acos(dot)

    if theta < 0.001:
        return (1 - t) * v1 + t * v2

    sin_theta = torch.sin(theta)
    return (torch.sin((1 - t) * theta) / sin_theta) * v1 + (torch.sin(t * theta) / sin_theta) * v2


def generate_waypoints(num_waypoints, shape, device, seed=None, walk_scale=1.0):
    """
    Generate random waypoints in latent space

    Args:
        num_waypoints: Number of waypoints to generate
        shape: Shape of noise tensors
        device: Device to use
        seed: Initial random seed
        walk_scale: Scale of random walk steps (smaller = more coherent walk)
    """
    if seed is not None:
        torch.manual_seed(seed)

    waypoints = []

    # First waypoint - random noise
    current = torch.randn(shape, device=device)
    waypoints.append(current)

    # Generate subsequent waypoints as random walk
    for i in range(num_waypoints - 1):
        # Random direction in noise space
        direction = torch.randn(shape, device=device)

        # Normalize direction and scale
        direction = direction / torch.norm(direction) * walk_scale

        # Take step in that direction
        next_point = current + direction
        waypoints.append(next_point)
        current = next_point

    return waypoints


def ddim_sample(model, diffusion, image_size, batch_size, channels, class_labels, device, initial_noise, ddim_steps=100):
    """DDIM sampling from given initial noise"""
    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    img = initial_noise

    for i in timesteps:
        t_tensor = torch.full((batch_size,), i, device=device, dtype=torch.long)
        predicted_noise = model(img, t_tensor, class_labels)

        alpha_t = diffusion.alphas_cumprod[i]
        alpha_t_prev = diffusion.alphas_cumprod[timesteps[timesteps.index(i) + 1]] if i != timesteps[-1] else torch.tensor(1.0, device=device)

        pred_x0 = (img - torch.sqrt(1 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)
        pred_x0 = torch.clamp(pred_x0, -1, 1)

        dir_xt = torch.sqrt(1 - alpha_t_prev) * predicted_noise
        img = torch.sqrt(alpha_t_prev) * pred_x0 + dir_xt

    return img


def main():
    parser = argparse.ArgumentParser(description='Generate texture morph via random walk')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/dit_rope_256_step_2000000.pt')
    parser.add_argument('--output', type=str, default='morph_walk')
    parser.add_argument('--class', dest='texture_class', type=int, default=9)
    parser.add_argument('--frames', type=int, default=120)
    parser.add_argument('--waypoints', type=int, default=6, help='Number of waypoints in the walk')
    parser.add_argument('--walk-scale', type=float, default=5.0, help='Step size between waypoints')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--loop', action='store_true', help='Loop back to start')

    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Loading checkpoint: {args.checkpoint}")

    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint['config']

    # Create model
    model = DiT_Texture_RoPE(
        img_size=config['img_size'],
        patch_size=config['patch_size'],
        in_channels=config['in_channels'],
        hidden_size=config['hidden_size'],
        depth=config['depth'],
        num_heads=config['num_heads'],
        mlp_ratio=config['mlp_ratio'],
        num_classes=config['num_classes']
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Model loaded from step {checkpoint['step']}")

    # Create diffusion
    diffusion = GaussianDiffusion(
        timesteps=config['timesteps'],
        beta_schedule=config['beta_schedule']
    )
    diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)

    # Create output directory
    os.makedirs(args.output, exist_ok=True)

    print(f"\nGenerating random walk with {args.waypoints} waypoints")
    print(f"Total frames: {args.frames}, Walk scale: {args.walk_scale}")
    print(f"Class: {args.texture_class}, Seed: {args.seed}\n")

    # Generate waypoints
    shape = (1, config['in_channels'], args.size, args.size)
    waypoints = generate_waypoints(args.waypoints, shape, device, args.seed, args.walk_scale)

    # Optionally loop back to start
    if args.loop:
        waypoints.append(waypoints[0])
        print("Looping back to start position")

    # Calculate frames per segment
    num_segments = len(waypoints) - 1
    frames_per_segment = args.frames // num_segments

    print(f"Segments: {num_segments}, Frames per segment: {frames_per_segment}\n")

    # Class label
    class_labels = torch.tensor([args.texture_class], device=device)

    frame_idx = 0
    with torch.no_grad():
        for seg_idx in range(num_segments):
            start_waypoint = waypoints[seg_idx]
            end_waypoint = waypoints[seg_idx + 1]

            # Calculate frames for this segment (last segment gets remaining frames)
            if seg_idx == num_segments - 1:
                segment_frames = args.frames - frame_idx
            else:
                segment_frames = frames_per_segment

            print(f"Segment {seg_idx + 1}/{num_segments}: {segment_frames} frames")

            for local_idx in tqdm(range(segment_frames), desc=f"Segment {seg_idx + 1}"):
                # Interpolation parameter within this segment
                t = local_idx / (segment_frames - 1) if segment_frames > 1 else 0.0

                # Spherical interpolation between waypoints
                noise_t = slerp(start_waypoint, end_waypoint, t)

                # Generate image
                img = ddim_sample(
                    model, diffusion, args.size, 1, config['in_channels'],
                    class_labels, device, noise_t, args.steps
                )

                # Save frame
                frame_path = os.path.join(args.output, f"frame_{frame_idx:04d}.png")
                save_image(img, frame_path, normalize=True, value_range=(-1, 1))
                frame_idx += 1

    print(f"\nSaved {frame_idx} frames to {args.output}")

    # Create video
    print("\nCreating video...")
    import subprocess
    video_path = os.path.join(args.output, "walk.mp4")
    cmd = [
        'ffmpeg', '-y', '-framerate', '24',
        '-i', os.path.join(args.output, 'frame_%04d.png'),
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
        '-crf', '15', '-preset', 'slow',
        video_path
    ]
    subprocess.run(cmd, capture_output=True)
    print(f"Video saved to {video_path}")


if __name__ == '__main__':
    main()
