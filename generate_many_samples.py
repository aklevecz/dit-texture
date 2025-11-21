"""
Generate many samples from a checkpoint
"""

import torch
from torchvision.utils import save_image
from PIL import Image
import os
from tqdm import tqdm

from dit_texture import DiT_Texture, GaussianDiffusion


# Texture categories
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
    """DDIM sampling"""
    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    img = torch.randn((batch_size, channels, image_size, image_size), device=device)

    for i in tqdm(timesteps, desc='Generating', leave=False):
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
    checkpoint_path = 'checkpoints/dit_texture_128_checkpoint_1.pt'
    output_dir = 'generated_samples'
    num_samples_per_class = 10  # Generate 10 of each texture type
    batch_size = 16
    ddim_steps = 100

    print("="*60)
    print("Generating Texture Samples")
    print("="*60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load checkpoint
    print(f"\nLoading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    config = checkpoint.get('config', {})
    img_size = config.get('img_size', 128)
    patch_size = config.get('patch_size', 8)
    hidden_size = config.get('hidden_size', 384)
    depth = config.get('depth', 8)
    num_heads = config.get('num_heads', 6)
    num_classes = config.get('num_classes', 47)

    print(f"Epoch: {checkpoint['epoch']}")
    print(f"Resolution: {img_size}x{img_size}")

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
    print("Model loaded!")

    # Setup diffusion
    diffusion = GaussianDiffusion(timesteps=1000, beta_schedule='cosine')
    diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Generate samples for each texture class
    print(f"\nGenerating {num_samples_per_class} samples for each of {num_classes} texture classes...")
    print(f"Total: {num_samples_per_class * num_classes} samples")
    print(f"DDIM steps: {ddim_steps}")

    all_samples = []
    all_labels = []

    for class_idx in tqdm(range(num_classes), desc='Classes'):
        texture_name = TEXTURE_CATEGORIES[class_idx] if class_idx < len(TEXTURE_CATEGORIES) else f"class_{class_idx}"

        # Generate samples for this class in batches
        class_samples = []
        remaining = num_samples_per_class

        while remaining > 0:
            current_batch = min(batch_size, remaining)
            class_labels = torch.full((current_batch,), class_idx, device=device, dtype=torch.long)

            with torch.no_grad():
                samples = ddim_sample(
                    model, diffusion,
                    image_size=img_size,
                    batch_size=current_batch,
                    channels=3,
                    class_labels=class_labels,
                    device=device,
                    ddim_steps=ddim_steps
                )

            class_samples.append(samples)
            remaining -= current_batch

        # Combine all samples for this class
        class_samples = torch.cat(class_samples, dim=0)

        # Save individual images
        class_dir = os.path.join(output_dir, texture_name)
        os.makedirs(class_dir, exist_ok=True)

        for i, sample in enumerate(class_samples):
            sample = (sample + 1) / 2  # Denormalize
            sample_path = os.path.join(class_dir, f'{texture_name}_{i:03d}.png')
            save_image(sample, sample_path)

        # Also collect for grid
        all_samples.append(class_samples)
        all_labels.extend([class_idx] * num_samples_per_class)

    # Save overview grids (one per texture class)
    print("\nSaving overview grids...")
    grids_dir = os.path.join(output_dir, 'grids')
    os.makedirs(grids_dir, exist_ok=True)

    for class_idx in range(num_classes):
        texture_name = TEXTURE_CATEGORIES[class_idx] if class_idx < len(TEXTURE_CATEGORIES) else f"class_{class_idx}"
        class_samples = all_samples[class_idx]
        class_samples = (class_samples + 1) / 2
        grid_path = os.path.join(grids_dir, f'{texture_name}_grid.png')
        save_image(class_samples, grid_path, nrow=5)

    # Save one big grid with all classes
    print("Saving master grid...")
    all_samples_tensor = torch.cat(all_samples, dim=0)
    all_samples_tensor = (all_samples_tensor + 1) / 2
    master_grid_path = os.path.join(output_dir, 'all_textures_grid.png')
    save_image(all_samples_tensor, master_grid_path, nrow=num_samples_per_class)

    print("\n" + "="*60)
    print("Generation Complete!")
    print("="*60)
    print(f"Individual images: {output_dir}/<texture_name>/")
    print(f"Per-class grids: {output_dir}/grids/")
    print(f"Master grid: {master_grid_path}")
    print(f"Total images generated: {num_samples_per_class * num_classes}")


if __name__ == '__main__':
    main()
