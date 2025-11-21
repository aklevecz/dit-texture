"""
Generate textures from trained DiT model

Usage:
    python generate.py --checkpoint checkpoints/dit_texture_checkpoint.pt --num_samples 16
"""

import torch
from torchvision.utils import save_image
from tqdm import tqdm
import argparse
import os

from dit_texture import DiT_Texture, GaussianDiffusion


# Texture categories (same order as training)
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


def ddim_sample(model, diffusion, image_size, batch_size, channels, class_labels, device, ddim_steps=100):
    """
    DDIM sampling - generates images from noise

    Args:
        model: Trained DiT model
        diffusion: GaussianDiffusion object
        image_size: Image resolution (64 or 128)
        batch_size: Number of images to generate
        channels: 3 for RGB
        class_labels: Tensor of class indices [batch_size]
        device: cuda or cpu
        ddim_steps: Number of denoising steps (lower = faster but lower quality)

    Returns:
        Generated images tensor [batch_size, 3, H, W]
    """
    # Create timestep schedule
    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    # Start from pure random noise
    img = torch.randn((batch_size, channels, image_size, image_size), device=device)

    # Iteratively denoise
    for i in tqdm(timesteps, desc='Generating'):
        t_tensor = torch.full((batch_size,), i, device=device, dtype=torch.long)

        # Model predicts the noise
        predicted_noise = model(img, t_tensor, class_labels)

        # DDIM denoising step
        alpha_t = diffusion.alphas_cumprod[i]
        alpha_t_prev = diffusion.alphas_cumprod[timesteps[timesteps.index(i) + 1]] if i != timesteps[-1] else torch.tensor(1.0, device=device)

        # Predict clean image
        pred_x0 = (img - torch.sqrt(1 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)
        pred_x0 = torch.clamp(pred_x0, -1, 1)

        # Get next step
        dir_xt = torch.sqrt(1 - alpha_t_prev) * predicted_noise
        img = torch.sqrt(alpha_t_prev) * pred_x0 + dir_xt

    return img


def main():
    parser = argparse.ArgumentParser(description='Generate textures from trained DiT model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint file')
    parser.add_argument('--num_samples', type=int, default=16, help='Number of samples to generate')
    parser.add_argument('--texture', type=str, default=None, help='Specific texture name (e.g., "banded", "dotted"). If not specified, generates from multiple classes.')
    parser.add_argument('--steps', type=int, default=100, help='Number of DDIM steps (20=fast, 100=high quality, 200=best)')
    parser.add_argument('--output', type=str, default='generated_textures.png', help='Output filename')
    parser.add_argument('--seed', type=int, default=None, help='Random seed for reproducibility')
    args = parser.parse_args()

    # Set random seed
    if args.seed is not None:
        torch.manual_seed(args.seed)
        print(f"Using random seed: {args.seed}")

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load checkpoint
    print(f"\nLoading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint.get('config', {})

    # Get config (with defaults for older checkpoints)
    img_size = config.get('img_size', 64)
    patch_size = config.get('patch_size', 8)
    hidden_size = config.get('hidden_size', 192)
    depth = config.get('depth', 6)
    num_heads = config.get('num_heads', 6)
    num_classes = config.get('num_classes', 47)

    print(f"Model config: {img_size}x{img_size}, {hidden_size} hidden, {depth} layers")
    print(f"Trained for {checkpoint['epoch']} epochs, loss: {checkpoint['loss']:.6f}")

    # Create model
    model = DiT_Texture(
        img_size=img_size,
        patch_size=patch_size,
        in_channels=3,
        hidden_size=hidden_size,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=4.0,
        num_classes=num_classes
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("Model loaded successfully!")

    # Setup diffusion
    diffusion = GaussianDiffusion(timesteps=1000, beta_schedule='cosine')
    diffusion.betas = diffusion.betas.to(device)
    diffusion.alphas = diffusion.alphas.to(device)
    diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)

    # Determine class labels
    if args.texture:
        # Generate specific texture
        if args.texture not in TEXTURE_CATEGORIES:
            print(f"\nError: Texture '{args.texture}' not found!")
            print(f"Available textures: {', '.join(TEXTURE_CATEGORIES)}")
            return

        texture_idx = TEXTURE_CATEGORIES.index(args.texture)
        class_labels = torch.full((args.num_samples,), texture_idx, device=device, dtype=torch.long)
        print(f"\nGenerating {args.num_samples} '{args.texture}' textures...")
    else:
        # Generate from multiple classes
        class_labels = torch.arange(0, min(args.num_samples, num_classes), device=device)
        if args.num_samples > num_classes:
            # Repeat if asking for more samples than classes
            extra = args.num_samples - num_classes
            class_labels = torch.cat([class_labels, torch.randint(0, num_classes, (extra,), device=device)])

        print(f"\nGenerating {args.num_samples} textures from classes: {class_labels.tolist()[:10]}{'...' if len(class_labels) > 10 else ''}")
        print(f"Classes: {', '.join([TEXTURE_CATEGORIES[i] for i in class_labels[:10].tolist()])}{'...' if len(class_labels) > 10 else ''}")

    # Generate!
    print(f"\nGenerating with {args.steps} DDIM steps...")
    with torch.no_grad():
        samples = ddim_sample(
            model, diffusion,
            image_size=img_size,
            batch_size=args.num_samples,
            channels=3,
            class_labels=class_labels,
            device=device,
            ddim_steps=args.steps
        )

    # Denormalize from [-1, 1] to [0, 1]
    samples = (samples + 1) / 2

    # Save
    nrow = 4 if args.num_samples >= 4 else args.num_samples
    save_image(samples, args.output, nrow=nrow)
    print(f"\n✓ Saved {args.num_samples} samples to {args.output}")

    # Also save individual images
    output_dir = os.path.splitext(args.output)[0] + '_individual'
    os.makedirs(output_dir, exist_ok=True)

    for i, sample in enumerate(samples):
        texture_name = TEXTURE_CATEGORIES[class_labels[i].item()] if class_labels[i] < len(TEXTURE_CATEGORIES) else f"class_{class_labels[i]}"
        individual_path = os.path.join(output_dir, f'{texture_name}_{i:03d}.png')
        save_image(sample, individual_path)

    print(f"✓ Saved individual images to {output_dir}/")


if __name__ == '__main__':
    main()
