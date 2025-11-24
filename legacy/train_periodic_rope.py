"""
Train DiT with Periodic RoPE for Seamless Textures

Training with:
1. Periodic RoPE for seamless tiling (toroidal topology)
2. Windowed attention for texture locality
3. Explicit tiling loss to enforce seamless boundaries
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
import os
from tqdm import tqdm

from dit_texture_periodic_rope import DiT_Texture_Periodic_RoPE, GaussianDiffusion


def compute_tiling_loss(x):
    """
    Compute loss that encourages seamless tiling

    Measures mismatch between opposite edges:
    - Left edge should match right edge
    - Top edge should match bottom edge
    """
    # Edge width for comparison (in pixels)
    edge_width = 4

    # Left vs Right edge
    left_edge = x[:, :, :, :edge_width]
    right_edge = x[:, :, :, -edge_width:]
    lr_loss = F.mse_loss(left_edge, right_edge)

    # Top vs Bottom edge
    top_edge = x[:, :, :edge_width, :]
    bottom_edge = x[:, :, -edge_width:, :]
    tb_loss = F.mse_loss(top_edge, bottom_edge)

    return lr_loss + tb_loss


def ddim_sample(model, diffusion, image_size, batch_size, channels, class_labels, device, ddim_steps=100):
    """DDIM sampling - works at ANY resolution with seamless tiling!"""
    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    img = torch.randn((batch_size, channels, image_size, image_size), device=device)

    for i in tqdm(timesteps, desc='Generating samples', leave=False):
        t_tensor = torch.full((batch_size,), i, device=device, dtype=torch.long)
        predicted_noise = model(img, t_tensor, class_labels)

        alpha_t = diffusion.alphas_cumprod[i]
        alpha_t_prev = diffusion.alphas_cumprod[timesteps[timesteps.index(i) + 1]] if i != timesteps[-1] else torch.tensor(1.0, device=device)

        pred_x0 = (img - torch.sqrt(1 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)
        pred_x0 = torch.clamp(pred_x0, -1, 1)

        dir_xt = torch.sqrt(1 - alpha_t_prev) * predicted_noise
        img = torch.sqrt(alpha_t_prev) * pred_x0 + dir_xt

    return img


def verify_tiling(img, save_path):
    """
    Create a 2x2 tiled version to visually verify seamless tiling

    Args:
        img: (C, H, W) tensor
        save_path: Path to save the tiled image
    """
    # Create 2x2 tiled version
    tiled = torch.cat([
        torch.cat([img, img], dim=2),  # Tile horizontally
        torch.cat([img, img], dim=2)   # Tile horizontally
    ], dim=1)  # Tile vertically

    save_image(tiled, save_path)


def load_dataset(root_dir, transform, num_images=None):
    """Load DTD dataset"""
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

    images = []
    labels = []

    for class_idx, category in enumerate(categories):
        category_dir = os.path.join(root_dir, 'images', category)
        if not os.path.exists(category_dir):
            continue

        img_files = [f for f in os.listdir(category_dir) if f.endswith(('.jpg', '.png'))]

        for img_name in img_files[:num_images] if num_images else img_files:
            img_path = os.path.join(category_dir, img_name)
            img = Image.open(img_path).convert('RGB')
            img_tensor = transform(img)
            images.append(img_tensor)
            labels.append(class_idx)

    print(f"Loaded {len(images)} images across {len(categories)} categories")
    return torch.stack(images), torch.tensor(labels), categories


def main():
    # ========================================
    # Configuration - 256x256 with Periodic RoPE
    # ========================================
    CONFIG = {
        # Model
        'img_size': 256,         # Train at 256x256
        'patch_size': 8,
        'in_channels': 3,
        'hidden_size': 512,
        'depth': 12,
        'num_heads': 8,
        'mlp_ratio': 4.0,
        'num_classes': 47,
        'window_size': 16,       # Window size for local attention

        # Training
        'batch_size': 8,
        'learning_rate': 1e-4,
        'max_epochs': 2000000,
        'grad_clip': 1.0,

        # Diffusion
        'timesteps': 1000,
        'beta_schedule': 'cosine',

        # Timestep sampling
        'uniform_sampling': False,  # Use importance sampling
        'min_snr_gamma': 5.0,       # Min-SNR weighting

        # Tiling loss
        'tiling_loss_weight': 0.0,  # Weight for tiling loss (disabled - periodic RoPE handles tiling)

        # Data
        'data_path': 'dtd',
        'num_images_per_class': None,

        # Checkpointing
        'checkpoint_dir': 'checkpoints_periodic',
        'save_every': 50000,
        'sample_every': 5000,
        'sample_size': 47,  # One per class
    }

    print("="*60)
    print("Training DiT with Periodic RoPE (Seamless Textures)")
    print("="*60)
    for k, v in CONFIG.items():
        print(f"{k:25s}: {v}")
    print("="*60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    # ========================================
    # Model
    # ========================================
    model = DiT_Texture_Periodic_RoPE(
        img_size=CONFIG['img_size'],
        patch_size=CONFIG['patch_size'],
        in_channels=CONFIG['in_channels'],
        hidden_size=CONFIG['hidden_size'],
        depth=CONFIG['depth'],
        num_heads=CONFIG['num_heads'],
        mlp_ratio=CONFIG['mlp_ratio'],
        num_classes=CONFIG['num_classes'],
        window_size=CONFIG['window_size']
    ).to(device)

    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ========================================
    # Diffusion
    # ========================================
    diffusion = GaussianDiffusion(
        timesteps=CONFIG['timesteps'],
        beta_schedule=CONFIG['beta_schedule']
    )
    diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)

    # ========================================
    # Data
    # ========================================
    transform = transforms.Compose([
        transforms.Resize(CONFIG['img_size']),
        transforms.CenterCrop(CONFIG['img_size']),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    images, labels, categories = load_dataset(
        CONFIG['data_path'],
        transform,
        CONFIG['num_images_per_class']
    )
    images, labels = images.to(device), labels.to(device)

    # ========================================
    # Optimizer
    # ========================================
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'])

    # ========================================
    # Training Loop
    # ========================================
    os.makedirs(CONFIG['checkpoint_dir'], exist_ok=True)
    os.makedirs('samples_periodic', exist_ok=True)
    os.makedirs('samples_periodic_tiled', exist_ok=True)

    step = 0
    pbar = tqdm(total=CONFIG['max_epochs'], desc='Training')

    while step < CONFIG['max_epochs']:
        # Sample batch
        idx = torch.randint(0, len(images), (CONFIG['batch_size'],))
        x0 = images[idx]
        y = labels[idx]

        # Sample timesteps
        if CONFIG['uniform_sampling']:
            t = torch.randint(0, CONFIG['timesteps'], (CONFIG['batch_size'],), device=device)
        else:
            # Importance sampling (favor difficult timesteps)
            t = torch.randint(0, CONFIG['timesteps'], (CONFIG['batch_size'] * 4,), device=device)
            # Select timesteps with higher loss (approximated by middle range)
            mid_t = CONFIG['timesteps'] // 2
            weights = 1.0 / (1.0 + torch.abs(t.float() - mid_t) / mid_t)
            t = t[torch.multinomial(weights, CONFIG['batch_size'])]

        # Forward diffusion
        noise = torch.randn_like(x0)
        alpha_t = diffusion.alphas_cumprod[t].reshape(-1, 1, 1, 1)
        xt = torch.sqrt(alpha_t) * x0 + torch.sqrt(1 - alpha_t) * noise

        # Predict noise
        predicted_noise = model(xt, t, y)

        # Noise prediction loss with Min-SNR weighting
        snr = alpha_t / (1 - alpha_t)
        snr_clamped = torch.clamp(snr, max=CONFIG['min_snr_gamma'])
        loss_weight = snr_clamped / snr
        noise_loss = (loss_weight * F.mse_loss(predicted_noise, noise, reduction='none')).mean()

        # Tiling loss (on predicted clean image x0)
        # Reconstruct x0 from predicted noise
        pred_x0 = (xt - torch.sqrt(1 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)
        pred_x0 = torch.clamp(pred_x0, -1, 1)

        tiling_loss = compute_tiling_loss(pred_x0)

        # Combined loss
        loss = noise_loss + CONFIG['tiling_loss_weight'] * tiling_loss

        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['grad_clip'])
        optimizer.step()

        # Logging
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'noise': f"{noise_loss.item():.4f}",
            'tile': f"{tiling_loss.item():.4f}"
        })
        pbar.update(1)

        # Sample
        if (step + 1) % CONFIG['sample_every'] == 0:
            model.eval()
            with torch.no_grad():
                # Sample at training resolution
                sample_labels = torch.arange(CONFIG['sample_size'], device=device) % CONFIG['num_classes']
                samples_256 = ddim_sample(
                    model, diffusion, 256, CONFIG['sample_size'], 3, sample_labels, device, ddim_steps=50
                )
                samples_256 = (samples_256 + 1) / 2
                save_image(samples_256, f'samples_periodic/step_{step+1:07d}_256.png', nrow=7)

                # Create tiled version of first sample to verify seamless tiling
                verify_tiling(
                    samples_256[0],
                    f'samples_periodic_tiled/step_{step+1:07d}_256_tiled.png'
                )

                # Also sample at different resolutions to show variable resolution capability!
                if (step + 1) % (CONFIG['sample_every'] * 5) == 0:
                    sample_labels_small = torch.arange(min(16, CONFIG['num_classes']), device=device)

                    # 128x128
                    samples_128 = ddim_sample(
                        model, diffusion, 128, len(sample_labels_small), 3, sample_labels_small, device, ddim_steps=50
                    )
                    save_image((samples_128 + 1) / 2, f'samples_periodic/step_{step+1:07d}_128.png', nrow=4)
                    verify_tiling((samples_128[0] + 1) / 2, f'samples_periodic_tiled/step_{step+1:07d}_128_tiled.png')

                    # 512x512 - use fewer steps and samples to speed up
                    # Only do this every 50k steps to save time
                    if (step + 1) % 50000 == 0:
                        sample_labels_tiny = torch.arange(min(4, CONFIG['num_classes']), device=device)
                        samples_512 = ddim_sample(
                            model, diffusion, 512, len(sample_labels_tiny), 3, sample_labels_tiny, device, ddim_steps=25
                        )
                        save_image((samples_512 + 1) / 2, f'samples_periodic/step_{step+1:07d}_512.png', nrow=2)
                        verify_tiling((samples_512[0] + 1) / 2, f'samples_periodic_tiled/step_{step+1:07d}_512_tiled.png')

            model.train()

        # Checkpoint
        if (step + 1) % CONFIG['save_every'] == 0:
            checkpoint = {
                'step': step + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': CONFIG
            }
            torch.save(checkpoint, f"{CONFIG['checkpoint_dir']}/dit_periodic_rope_256_step_{step+1}.pt")
            print(f"\nSaved checkpoint at step {step+1}")

        step += 1

    pbar.close()
    print("\nTraining complete!")


if __name__ == '__main__':
    main()
