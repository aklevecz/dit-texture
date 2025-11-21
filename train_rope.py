"""
Train DiT with RoPE for Variable Resolution Support

Training at 256x256 with the ability to inference at any resolution!
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
import os
from tqdm import tqdm
import csv
from collections import deque

from dit_texture_rope import DiT_Texture_RoPE, GaussianDiffusion


def ddim_sample(model, diffusion, image_size, batch_size, channels, class_labels, device, ddim_steps=100):
    """DDIM sampling - works at ANY resolution!"""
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
    # Configuration - 256x256 with RoPE
    # ========================================
    CONFIG = {
        # Model
        'img_size': 256,         # Train at 256x256
        'patch_size': 8,
        'in_channels': 3,
        'hidden_size': 512,      # Larger for higher res
        'depth': 12,             # Deeper
        'num_heads': 8,
        'mlp_ratio': 4.0,
        'num_classes': 47,

        # Training
        'batch_size': 8,         # Smaller batch for 256x256
        'learning_rate': 1e-4,
        'max_epochs': 2000000,
        'grad_clip': 1.0,

        # Diffusion
        'timesteps': 1000,
        'beta_schedule': 'cosine',

        # Timestep sampling
        'uniform_sampling': False,  # Use importance sampling
        'min_snr_gamma': 5.0,       # Min-SNR weighting

        # Data
        'data_path': 'dtd',
        'num_images_per_class': None,

        # Checkpointing
        'checkpoint_dir': 'checkpoints',
        'save_every': 50000,
        'sample_every': 5000,
        'sample_size': 47,  # One per class
    }

    print("="*60)
    print("Training DiT with RoPE (Variable Resolution)")
    print("="*60)
    for k, v in CONFIG.items():
        print(f"{k:20s}: {v}")
    print("="*60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    # ========================================
    # Model
    # ========================================
    model = DiT_Texture_RoPE(
        img_size=CONFIG['img_size'],
        patch_size=CONFIG['patch_size'],
        in_channels=CONFIG['in_channels'],
        hidden_size=CONFIG['hidden_size'],
        depth=CONFIG['depth'],
        num_heads=CONFIG['num_heads'],
        mlp_ratio=CONFIG['mlp_ratio'],
        num_classes=CONFIG['num_classes']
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
    # Resume from checkpoint if available
    # ========================================
    os.makedirs(CONFIG['checkpoint_dir'], exist_ok=True)
    os.makedirs('samples_rope', exist_ok=True)

    start_step = 0
    checkpoint_files = [f for f in os.listdir(CONFIG['checkpoint_dir']) if f.startswith('dit_rope_256_step_')]
    checkpoint_files = sorted(checkpoint_files, key=lambda x: int(x.split('_')[-1].replace('.pt', '')))

    if checkpoint_files:
        latest_checkpoint = os.path.join(CONFIG['checkpoint_dir'], checkpoint_files[-1])
        print(f"\nResuming from checkpoint: {latest_checkpoint}")
        checkpoint = torch.load(latest_checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_step = checkpoint['step']
        print(f"Resuming from step {start_step}")
    else:
        print("\nNo checkpoint found, starting from scratch")

    # ========================================
    # Training Loop
    # ========================================
    # Loss logging
    loss_log_file = 'training_loss_rope.csv'
    loss_history = deque(maxlen=1000)  # Running average over 1000 steps

    # Create or append to CSV
    csv_exists = os.path.exists(loss_log_file)
    csv_file = open(loss_log_file, 'a', newline='')
    csv_writer = csv.writer(csv_file)
    if not csv_exists:
        csv_writer.writerow(['step', 'loss', 'loss_ma_100', 'loss_ma_1000'])
        csv_file.flush()

    step = start_step
    pbar = tqdm(total=CONFIG['max_epochs'], initial=start_step, desc='Training')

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

        # Loss with Min-SNR weighting
        snr = alpha_t / (1 - alpha_t)
        snr_clamped = torch.clamp(snr, max=CONFIG['min_snr_gamma'])
        loss_weight = snr_clamped / snr
        loss = (loss_weight * F.mse_loss(predicted_noise, noise, reduction='none')).mean()

        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['grad_clip'])
        optimizer.step()

        # Logging
        current_loss = loss.item()
        loss_history.append(current_loss)

        # Compute moving averages
        if len(loss_history) >= 100:
            loss_ma_100 = sum(list(loss_history)[-100:]) / 100
        else:
            loss_ma_100 = sum(loss_history) / len(loss_history)

        loss_ma_1000 = sum(loss_history) / len(loss_history)

        # Log to CSV every 100 steps
        if (step + 1) % 100 == 0:
            csv_writer.writerow([step + 1, current_loss, loss_ma_100, loss_ma_1000])
            csv_file.flush()

        pbar.set_postfix({
            'loss': f"{current_loss:.4f}",
            'ma_100': f"{loss_ma_100:.4f}",
            'ma_1000': f"{loss_ma_1000:.4f}"
        })
        pbar.update(1)

        # Checkpoint - SAVE BEFORE SAMPLING!
        if (step + 1) % CONFIG['save_every'] == 0:
            checkpoint = {
                'step': step + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': CONFIG
            }
            torch.save(checkpoint, f"{CONFIG['checkpoint_dir']}/dit_rope_256_step_{step+1}.pt")
            print(f"\nSaved checkpoint at step {step+1}")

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
                save_image(samples_256, f'samples_rope/step_{step+1:07d}_256.png', nrow=7)

                # Also sample at 128x128 to show variable resolution capability
                if (step + 1) % (CONFIG['sample_every'] * 5) == 0:
                    sample_labels_small = torch.arange(min(16, CONFIG['num_classes']), device=device)

                    # 128x128
                    samples_128 = ddim_sample(
                        model, diffusion, 128, len(sample_labels_small), 3, sample_labels_small, device, ddim_steps=50
                    )
                    save_image((samples_128 + 1) / 2, f'samples_rope/step_{step+1:07d}_128.png', nrow=4)

            model.train()

        step += 1

    pbar.close()
    csv_file.close()
    print("\nTraining complete!")


if __name__ == '__main__':
    main()
