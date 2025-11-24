"""
Generate samples from trained DiT-RoPE model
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

    for i in tqdm(timesteps, desc=f'Generating {image_size}x{image_size} samples'):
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
    output_dir = 'samples_rope_final'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Device: {device}")
    print(f"Loading checkpoint: {checkpoint_path}")

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint['config']

    print("\nModel configuration:")
    for k, v in config.items():
        print(f"  {k:20s}: {v}")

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

    print(f"\nModel loaded successfully from step {checkpoint['step']}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create diffusion
    diffusion = GaussianDiffusion(
        timesteps=config['timesteps'],
        beta_schedule=config['beta_schedule']
    )
    diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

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
    print("Generating samples at multiple resolutions")
    print(f"{'='*60}\n")

    with torch.no_grad():
        # Generate at 256x256 (training resolution) - all classes
        print("Generating 256x256 samples (all 47 classes)...")
        sample_labels = torch.arange(47, device=device)
        samples_256 = ddim_sample(
            model, diffusion, 256, 47, 3, sample_labels, device, ddim_steps=50
        )
        samples_256 = (samples_256 + 1) / 2
        save_image(samples_256, f'{output_dir}/all_classes_256x256.png', nrow=7)
        print(f"Saved: {output_dir}/all_classes_256x256.png\n")

        # Generate at 128x128 to show variable resolution capability
        print("Generating 128x128 samples (first 16 classes)...")
        sample_labels_small = torch.arange(16, device=device)
        samples_128 = ddim_sample(
            model, diffusion, 128, 16, 3, sample_labels_small, device, ddim_steps=50
        )
        samples_128 = (samples_128 + 1) / 2
        save_image(samples_128, f'{output_dir}/first_16_classes_128x128.png', nrow=4)
        print(f"Saved: {output_dir}/first_16_classes_128x128.png\n")

        # Generate at 384x384 to really show variable resolution capability
        print("Generating 384x384 samples (first 9 classes)...")
        sample_labels_large = torch.arange(9, device=device)
        samples_384 = ddim_sample(
            model, diffusion, 384, 9, 3, sample_labels_large, device, ddim_steps=50
        )
        samples_384 = (samples_384 + 1) / 2
        save_image(samples_384, f'{output_dir}/first_9_classes_384x384.png', nrow=3)
        print(f"Saved: {output_dir}/first_9_classes_384x384.png\n")

        # Generate individual samples for interesting textures at high resolution
        interesting_textures = ['swirly', 'marbled', 'crystalline', 'woven', 'honelycombed', 'spiralled']
        print("Generating high-res samples for interesting textures...")
        for texture_name in interesting_textures:
            if texture_name in categories:
                class_idx = categories.index(texture_name)
                print(f"  {texture_name} (class {class_idx})...")

                # 256x256
                label = torch.tensor([class_idx], device=device)
                sample = ddim_sample(model, diffusion, 256, 1, 3, label, device, ddim_steps=100)
                sample = (sample + 1) / 2
                save_image(sample, f'{output_dir}/{texture_name}_256x256.png')

                # 384x384
                sample = ddim_sample(model, diffusion, 384, 1, 3, label, device, ddim_steps=100)
                sample = (sample + 1) / 2
                save_image(sample, f'{output_dir}/{texture_name}_384x384.png')

    print(f"\n{'='*60}")
    print("Sample generation complete!")
    print(f"Output directory: {output_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
