"""
Simple morphing between two textures by interpolating initial noise
Based on existing generate_dataset_rope.py structure
"""

import torch
from torchvision.utils import save_image
from tqdm import tqdm
import os
import argparse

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
    parser = argparse.ArgumentParser(description='Generate texture morph sequence')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/dit_rope_256_step_2000000.pt')
    parser.add_argument('--output', type=str, default='morph_output')
    parser.add_argument('--class', dest='texture_class', type=int, default=9)
    parser.add_argument('--frames', type=int, default=20)
    parser.add_argument('--seed-start', type=int, default=42)
    parser.add_argument('--seed-end', type=int, default=999)
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--steps', type=int, default=100)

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

    print(f"\nGenerating {args.frames} morph frames")
    print(f"Class: {args.texture_class}, Seeds: {args.seed_start} -> {args.seed_end}\n")

    # Generate start and end noise
    torch.manual_seed(args.seed_start)
    noise_start = torch.randn((1, config['in_channels'], args.size, args.size), device=device)

    torch.manual_seed(args.seed_end)
    noise_end = torch.randn((1, config['in_channels'], args.size, args.size), device=device)

    # Class label
    class_labels = torch.tensor([args.texture_class], device=device)

    with torch.no_grad():
        for frame_idx in tqdm(range(args.frames)):
            # Interpolation parameter
            t = frame_idx / (args.frames - 1)

            # Spherical interpolation
            noise_t = slerp(noise_start, noise_end, t)

            # Generate image
            img = ddim_sample(
                model, diffusion, args.size, 1, config['in_channels'],
                class_labels, device, noise_t, args.steps
            )

            # Save frame
            frame_path = os.path.join(args.output, f"frame_{frame_idx:04d}.png")
            save_image(img, frame_path, normalize=True, value_range=(-1, 1))

    print(f"\nSaved {args.frames} frames to {args.output}")


if __name__ == '__main__':
    main()
