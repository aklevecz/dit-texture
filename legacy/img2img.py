"""
Image-to-Image Generation with DiT-RoPE

This script allows you to:
1. Load an input texture image
2. Transform it while preserving some structure
3. Guide it toward a specific texture class
4. Control the strength of the transformation

Usage:
    python img2img.py --input path/to/image.png --class striped --strength 0.7 --output output.png
"""

import torch
from torchvision.utils import save_image
from PIL import Image
import torchvision.transforms as transforms
import argparse
import os

from dit_texture_rope import DiT_Texture_RoPE, GaussianDiffusion


# Texture categories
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


def ddim_sample_img2img(
    model,
    diffusion,
    init_image,
    image_size,
    batch_size,
    channels,
    class_labels,
    device,
    strength=0.7,
    ddim_steps=50
):
    """
    DDIM sampling for image-to-image generation

    Args:
        model: DiT model
        diffusion: GaussianDiffusion object
        init_image: Starting image tensor (B, C, H, W) in range [-1, 1]
        image_size: Output image size
        batch_size: Batch size
        channels: Number of channels
        class_labels: Target class labels
        device: Device to run on
        strength: How much to transform (0.0 = no change, 1.0 = complete regeneration)
        ddim_steps: Number of DDIM steps

    Returns:
        Generated images
    """
    # Calculate timestep ranges
    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    # Determine starting timestep based on strength
    # strength=0.0 -> start from t=0 (no change)
    # strength=1.0 -> start from t=max (full regeneration)
    start_step = int(strength * len(timesteps))
    start_timestep = timesteps[0] if start_step >= len(timesteps) else timesteps[start_step]

    # Add noise to the init image to get starting point
    noise = torch.randn_like(init_image)
    t_start = torch.full((batch_size,), start_timestep, device=device, dtype=torch.long)
    img = diffusion.q_sample(init_image, t_start, noise=noise)

    # Find the index in timesteps list
    start_idx = timesteps.index(start_timestep)

    print(f"Starting from timestep {start_timestep} (step {start_idx}/{len(timesteps)})")
    print(f"Denoising for {start_idx} steps...")

    # DDIM denoising loop - only denoise from start_timestep to 0
    for idx in range(start_idx):
        i = timesteps[idx]
        t_tensor = torch.full((batch_size,), i, device=device, dtype=torch.long)

        # Predict noise
        predicted_noise = model(img, t_tensor, class_labels)

        # DDIM sampling step
        alpha_t = diffusion.alphas_cumprod[i]
        alpha_t_prev = diffusion.alphas_cumprod[timesteps[idx + 1]] if idx + 1 < len(timesteps) else torch.tensor(1.0, device=device)

        # Predict x0
        pred_x0 = (img - torch.sqrt(1 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)
        pred_x0 = torch.clamp(pred_x0, -1, 1)

        # Direction pointing to xt
        dir_xt = torch.sqrt(1 - alpha_t_prev) * predicted_noise

        # Next step
        img = torch.sqrt(alpha_t_prev) * pred_x0 + dir_xt

    return img


def load_image(image_path, image_size=256):
    """Load and preprocess an image"""
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # Scale to [-1, 1]
    ])

    image = Image.open(image_path).convert('RGB')
    return transform(image).unsqueeze(0)  # Add batch dimension


def main():
    parser = argparse.ArgumentParser(description='Image-to-Image generation with DiT-RoPE')
    parser.add_argument('--input', type=str, required=True, help='Path to input image')
    parser.add_argument('--output', type=str, default='output_img2img.png', help='Output path')
    parser.add_argument('--class', dest='texture_class', type=str, required=True,
                        help=f'Target texture class. Options: {", ".join(CATEGORIES)}')
    parser.add_argument('--strength', type=float, default=0.7,
                        help='Transformation strength (0.0=no change, 1.0=full regeneration)')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/dit_rope_256_step_2000000.pt',
                        help='Path to model checkpoint')
    parser.add_argument('--image-size', type=int, default=256, help='Output image size')
    parser.add_argument('--steps', type=int, default=50, help='Number of DDIM steps')
    parser.add_argument('--seed', type=int, default=None, help='Random seed')
    parser.add_argument('--batch', type=int, default=1, help='Number of variations to generate')

    args = parser.parse_args()

    # Validate texture class
    if args.texture_class not in CATEGORIES:
        print(f"Error: '{args.texture_class}' is not a valid texture class.")
        print(f"Available classes: {', '.join(CATEGORIES)}")
        return

    # Set seed if provided
    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Input image: {args.input}")
    print(f"Target class: {args.texture_class}")
    print(f"Strength: {args.strength}")

    # Load checkpoint
    print(f"\nLoading checkpoint: {args.checkpoint}")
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

    # Move diffusion parameters to device
    diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)
    diffusion.sqrt_alphas_cumprod = diffusion.sqrt_alphas_cumprod.to(device)
    diffusion.sqrt_one_minus_alphas_cumprod = diffusion.sqrt_one_minus_alphas_cumprod.to(device)

    # Load input image
    print(f"\nLoading input image...")
    init_image = load_image(args.input, args.image_size).to(device)
    print(f"Image loaded: {init_image.shape}")

    # Get class label
    class_idx = CATEGORIES.index(args.texture_class)

    # Generate variations
    print(f"\nGenerating {args.batch} variation(s)...")

    with torch.no_grad():
        # Repeat init image for batch
        init_image_batch = init_image.repeat(args.batch, 1, 1, 1)

        # Create class labels
        class_labels = torch.full((args.batch,), class_idx, device=device, dtype=torch.long)

        # Generate
        samples = ddim_sample_img2img(
            model=model,
            diffusion=diffusion,
            init_image=init_image_batch,
            image_size=args.image_size,
            batch_size=args.batch,
            channels=3,
            class_labels=class_labels,
            device=device,
            strength=args.strength,
            ddim_steps=args.steps
        )

        # Normalize to [0, 1]
        samples = (samples + 1) / 2
        init_image_normalized = (init_image + 1) / 2

        # Save outputs
        if args.batch == 1:
            # Single output
            save_image(samples[0], args.output)
            print(f"\nOutput saved to: {args.output}")
        else:
            # Multiple outputs - create grid and individual files
            # Save grid
            all_images = torch.cat([init_image_normalized, samples], dim=0)
            grid_path = args.output.replace('.png', '_grid.png')
            save_image(all_images, grid_path, nrow=args.batch + 1)
            print(f"\nGrid saved to: {grid_path}")

            # Save individual files
            output_dir = os.path.dirname(args.output) or '.'
            output_name = os.path.splitext(os.path.basename(args.output))[0]

            for i in range(args.batch):
                output_path = os.path.join(output_dir, f"{output_name}_{i:02d}.png")
                save_image(samples[i], output_path)
            print(f"Individual outputs saved: {output_name}_00.png to {output_name}_{args.batch-1:02d}.png")


if __name__ == '__main__':
    main()
