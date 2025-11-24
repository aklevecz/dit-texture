"""
Progressive Upscaling using DiT-RoPE's native variable resolution + img2img

This approach:
1. Loads a 256x256 texture
2. Resizes it to higher resolution using bicubic interpolation
3. Uses img2img with LOW strength to refine details at native resolution
4. The model fills in realistic texture details instead of just interpolating

This works because:
- RoPE allows the model to work at ANY resolution natively
- img2img preserves the structure while adding detail
- Low strength (0.2-0.4) keeps the composition while enhancing quality
"""

import torch
from torchvision.utils import save_image
from PIL import Image
import torchvision.transforms as transforms
import argparse
import os
from tqdm import tqdm

from dit_texture_rope import DiT_Texture_RoPE, GaussianDiffusion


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


def ddim_sample_img2img(model, diffusion, init_image, class_labels, device, strength=0.3, ddim_steps=50):
    """
    DDIM sampling for img2img at ANY resolution

    Args:
        model: DiT model (works at any resolution with RoPE!)
        diffusion: GaussianDiffusion
        init_image: (B, C, H, W) at target resolution
        class_labels: (B,) class indices
        device: device
        strength: transformation strength (0.2-0.4 recommended for upscaling)
        ddim_steps: number of steps
    """
    batch_size = init_image.shape[0]

    # Calculate timestep ranges
    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    # Determine starting timestep based on strength
    start_step = int(strength * len(timesteps))
    start_timestep = timesteps[0] if start_step >= len(timesteps) else timesteps[start_step]

    # Add noise to the init image
    noise = torch.randn_like(init_image)
    t_start = torch.full((batch_size,), start_timestep, device=device, dtype=torch.long)
    img = diffusion.q_sample(init_image, t_start, noise=noise)

    # Find the index in timesteps list
    start_idx = timesteps.index(start_timestep)

    # DDIM denoising loop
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


def upscale_texture(
    image_path,
    output_path,
    model,
    diffusion,
    device,
    target_size=512,
    texture_class=None,
    strength=0.3,
    steps=50
):
    """
    Upscale a single texture image

    Args:
        image_path: Path to input image
        output_path: Path to save output
        model: DiT model
        diffusion: GaussianDiffusion
        device: device
        target_size: Target resolution (512, 1024, etc.)
        texture_class: Class name (auto-detect from path if None)
        strength: img2img strength (0.2-0.4 recommended)
        steps: DDIM steps
    """
    # Auto-detect class from path if not provided
    if texture_class is None:
        for cat in CATEGORIES:
            if cat in image_path:
                texture_class = cat
                break
        if texture_class is None:
            raise ValueError(f"Could not detect texture class from path: {image_path}")

    class_idx = CATEGORIES.index(texture_class)

    # Load and resize image using bicubic interpolation
    transform = transforms.Compose([
        transforms.Resize(target_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(target_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    image = Image.open(image_path).convert('RGB')
    init_image = transform(image).unsqueeze(0).to(device)

    # Refine with img2img
    class_labels = torch.tensor([class_idx], device=device, dtype=torch.long)

    with torch.no_grad():
        output = ddim_sample_img2img(
            model, diffusion, init_image, class_labels, device, strength, steps
        )

    # Save
    output = (output + 1) / 2
    save_image(output[0], output_path)


def main():
    parser = argparse.ArgumentParser(description='Upscale textures using DiT-RoPE img2img')
    parser.add_argument('--input', type=str, required=True, help='Input image or directory')
    parser.add_argument('--output', type=str, required=True, help='Output path or directory')
    parser.add_argument('--size', type=int, default=512, help='Target size (512, 1024, 2048, etc.)')
    parser.add_argument('--strength', type=float, default=0.3,
                        help='Refinement strength (0.2-0.4 recommended, lower=more faithful)')
    parser.add_argument('--steps', type=int, default=50, help='DDIM steps')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/dit_rope_256_step_2000000.pt')
    parser.add_argument('--class', dest='texture_class', type=str, default=None,
                        help='Texture class (auto-detect if not provided)')
    parser.add_argument('--batch', action='store_true', help='Process entire directory')

    args = parser.parse_args()

    # Validate size is divisible by patch size
    if args.size % 8 != 0:
        print(f"Warning: Size {args.size} should be divisible by 8 (patch size)")
        args.size = (args.size // 8) * 8
        print(f"Adjusted to: {args.size}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Target size: {args.size}x{args.size}")
    print(f"Refinement strength: {args.strength}")

    # Load checkpoint
    print(f"\nLoading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint['config']

    # Create model
    model = DiT_Texture_RoPE(
        img_size=config['img_size'],  # Original training size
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
    diffusion.sqrt_alphas_cumprod = diffusion.sqrt_alphas_cumprod.to(device)
    diffusion.sqrt_one_minus_alphas_cumprod = diffusion.sqrt_one_minus_alphas_cumprod.to(device)

    # Process
    if args.batch:
        # Process directory
        if not os.path.isdir(args.input):
            print(f"Error: {args.input} is not a directory")
            return

        os.makedirs(args.output, exist_ok=True)

        # Get all categories
        categories = [d for d in os.listdir(args.input)
                     if os.path.isdir(os.path.join(args.input, d))]

        print(f"\nProcessing {len(categories)} categories...")

        for category in categories:
            if category not in CATEGORIES:
                continue

            input_cat_dir = os.path.join(args.input, category)
            output_cat_dir = os.path.join(args.output, category)
            os.makedirs(output_cat_dir, exist_ok=True)

            images = [f for f in os.listdir(input_cat_dir) if f.endswith('.png')]

            print(f"\n{category}: {len(images)} images")

            for img_name in tqdm(images, desc=category):
                input_path = os.path.join(input_cat_dir, img_name)
                output_path = os.path.join(output_cat_dir, img_name)

                try:
                    upscale_texture(
                        input_path, output_path, model, diffusion, device,
                        args.size, category, args.strength, args.steps
                    )
                except Exception as e:
                    print(f"\nError processing {img_name}: {e}")
                    continue

        print(f"\n{'='*60}")
        print("Batch upscaling complete!")
        print(f"Output directory: {args.output}")
        print(f"{'='*60}")

    else:
        # Process single image
        print(f"\nUpscaling: {args.input}")

        upscale_texture(
            args.input, args.output, model, diffusion, device,
            args.size, args.texture_class, args.strength, args.steps
        )

        print(f"\nOutput saved to: {args.output}")


if __name__ == '__main__':
    main()
