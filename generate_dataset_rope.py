"""
Generate dataset of 100 samples per class from trained DiT-RoPE model
"""

import torch
from torchvision.utils import save_image
from tqdm import tqdm
import os

from dit_texture_rope import DiT_Texture_RoPE, GaussianDiffusion


def ddim_sample(model, diffusion, image_size, batch_size, channels, class_labels, device, ddim_steps=100):
    """DDIM sampling - works at ANY resolution!"""
    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    img = torch.randn((batch_size, channels, image_size, image_size), device=device)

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
    # Configuration
    checkpoint_path = 'checkpoints/dit_rope_256_step_2000000.pt'
    output_dir = 'generated_dataset_rope_256'
    image_size = 256
    samples_per_class = 100
    batch_size = 10  # Generate 10 at a time
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Device: {device}")
    print(f"Loading checkpoint: {checkpoint_path}")

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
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

    # Texture categories
    categories = [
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

    print(f"\n{'='*60}")
    print(f"Generating {samples_per_class} samples per class at {image_size}x{image_size}")
    print(f"Total samples: {len(categories) * samples_per_class}")
    print(f"{'='*60}\n")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    with torch.no_grad():
        for class_idx, category in enumerate(tqdm(categories, desc='Classes')):
            # Create category directory
            category_dir = os.path.join(output_dir, category)
            os.makedirs(category_dir, exist_ok=True)

            # Generate samples in batches
            num_batches = (samples_per_class + batch_size - 1) // batch_size
            sample_idx = 0

            for batch_idx in tqdm(range(num_batches), desc=f'{category}', leave=False):
                # Determine batch size for this iteration
                current_batch_size = min(batch_size, samples_per_class - sample_idx)

                # Generate batch
                class_labels = torch.full((current_batch_size,), class_idx, device=device, dtype=torch.long)
                samples = ddim_sample(
                    model, diffusion, image_size, current_batch_size, 3, class_labels, device, ddim_steps=50
                )

                # Normalize to [0, 1]
                samples = (samples + 1) / 2

                # Save individual images
                for i in range(current_batch_size):
                    save_image(samples[i], os.path.join(category_dir, f'{category}_{sample_idx:04d}.png'))
                    sample_idx += 1

    print(f"\n{'='*60}")
    print("Dataset generation complete!")
    print(f"Output directory: {output_dir}")
    print(f"Total images: {len(categories) * samples_per_class}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
