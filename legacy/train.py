"""
Production Training Script for DiT Texture Generation

This script incorporates all the lessons learned:
- Weighted timestep sampling (focus on early timesteps)
- DDIM sampling for evaluation
- Proper checkpointing
- Organized output folders
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
import os
from tqdm import tqdm

from dit_texture import DiT_Texture, GaussianDiffusion


def ddim_sample(model, diffusion, image_size, batch_size, channels, class_labels, device, ddim_steps=100):
    """
    DDIM sampling - deterministic, cleaner results
    """
    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    img = torch.randn((batch_size, channels, image_size, image_size), device=device)

    for i in tqdm(timesteps, desc='Generating samples', leave=False):
        t_tensor = torch.full((batch_size,), i, device=device, dtype=torch.long)
        predicted_noise = model(img, t_tensor, class_labels)

        alpha_t = diffusion.alphas_cumprod[i]
        alpha_t_prev = diffusion.alphas_cumprod[timesteps[timesteps.index(i) + 1]] if i != timesteps[-1] else torch.tensor(1.0, device=device)

        # Predict x0
        pred_x0 = (img - torch.sqrt(1 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)
        pred_x0 = torch.clamp(pred_x0, -1, 1)

        # DDIM update
        dir_xt = torch.sqrt(1 - alpha_t_prev) * predicted_noise
        img = torch.sqrt(alpha_t_prev) * pred_x0 + dir_xt

    return img


def load_dataset(root_dir, transform, num_images=None):
    """
    Load DTD dataset

    Args:
        root_dir: Path to dtd folder
        transform: Torchvision transforms
        num_images: Optional limit on number of images (for testing)

    Returns:
        images: Tensor of images
        labels: Tensor of class labels
        categories: List of category names
    """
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
    # Configuration
    # ========================================
    CONFIG = {
        # Model
        'img_size': 64,
        'patch_size': 8,
        'in_channels': 3,
        'hidden_size': 192,  # Larger model from successful overfit test
        'depth': 6,
        'num_heads': 6,
        'mlp_ratio': 4.0,
        'num_classes': 47,

        # Training
        'batch_size': 32,
        'learning_rate': 1e-4,
        'max_epochs': 500000,  # Train for a very long time
        'grad_clip': 1.0,

        # Diffusion
        'timesteps': 1000,
        'beta_schedule': 'cosine',

        # Timestep sampling strategy
        'early_timestep_prob': 0.5,  # 50% of time, sample from early timesteps
        'early_timestep_max': 400,   # "Early" = t < 400

        # Checkpointing & Logging
        'checkpoint_every': 1000,
        'sample_every': 2000,
        'log_every': 100,
        'num_eval_samples': 16,  # Generate 16 samples for evaluation
        'ddim_steps': 100,

        # Paths
        'data_dir': 'dtd',
        'checkpoint_dir': 'checkpoints',
        'sample_dir': 'samples',
        'checkpoint_name': 'dit_texture_checkpoint.pt',

        # Optional: Limit dataset for faster experimentation
        'max_images_per_class': None,  # None = use all images, or set to e.g., 10 for testing
    }

    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print("\n" + "="*60)
    print("DiT Texture Generation - Production Training")
    print("="*60)
    for key, value in CONFIG.items():
        print(f"  {key}: {value}")
    print("="*60 + "\n")

    # Create directories
    os.makedirs(CONFIG['checkpoint_dir'], exist_ok=True)
    os.makedirs(CONFIG['sample_dir'], exist_ok=True)

    # ========================================
    # Load Dataset
    # ========================================
    transform = transforms.Compose([
        transforms.Resize(CONFIG['img_size']),
        transforms.CenterCrop(CONFIG['img_size']),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    all_images, all_labels, categories = load_dataset(
        CONFIG['data_dir'],
        transform,
        num_images=CONFIG['max_images_per_class']
    )

    dataset_size = len(all_images)
    all_images = all_images.to(device)
    all_labels = all_labels.to(device)

    # ========================================
    # Create Model
    # ========================================
    model = DiT_Texture(
        img_size=CONFIG['img_size'],
        patch_size=CONFIG['patch_size'],
        in_channels=CONFIG['in_channels'],
        hidden_size=CONFIG['hidden_size'],
        depth=CONFIG['depth'],
        num_heads=CONFIG['num_heads'],
        mlp_ratio=CONFIG['mlp_ratio'],
        num_classes=CONFIG['num_classes']
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}\n")

    # ========================================
    # Setup Training
    # ========================================
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'])
    diffusion = GaussianDiffusion(
        timesteps=CONFIG['timesteps'],
        beta_schedule=CONFIG['beta_schedule']
    )

    # Move diffusion to device
    diffusion.betas = diffusion.betas.to(device)
    diffusion.alphas = diffusion.alphas.to(device)
    diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)
    diffusion.alphas_cumprod_prev = diffusion.alphas_cumprod_prev.to(device)
    diffusion.sqrt_alphas_cumprod = diffusion.sqrt_alphas_cumprod.to(device)
    diffusion.sqrt_one_minus_alphas_cumprod = diffusion.sqrt_one_minus_alphas_cumprod.to(device)
    diffusion.posterior_variance = diffusion.posterior_variance.to(device)

    # ========================================
    # Load Checkpoint if exists
    # ========================================
    checkpoint_path = os.path.join(CONFIG['checkpoint_dir'], CONFIG['checkpoint_name'])
    start_epoch = 1

    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        print(f"Resuming from epoch {start_epoch}\n")

    # ========================================
    # Training Loop
    # ========================================
    print("Starting training...\n")

    for epoch in range(start_epoch, CONFIG['max_epochs'] + 1):
        model.train()

        # Sample random batch
        batch_indices = torch.randint(0, dataset_size, (CONFIG['batch_size'],))
        batch_images = all_images[batch_indices]
        batch_labels = all_labels[batch_indices]

        # Weighted timestep sampling
        # Focus more on early timesteps where model struggles
        if torch.rand(1).item() < CONFIG['early_timestep_prob']:
            t = torch.randint(0, CONFIG['early_timestep_max'], (CONFIG['batch_size'],), device=device).long()
        else:
            t = torch.randint(0, CONFIG['timesteps'], (CONFIG['batch_size'],), device=device).long()

        # Forward diffusion (add noise)
        noise = torch.randn_like(batch_images)
        x_noisy = diffusion.q_sample(batch_images, t, noise=noise)

        # Predict noise
        predicted_noise = model(x_noisy, t, batch_labels)

        # Calculate loss
        loss = F.mse_loss(predicted_noise, noise)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['grad_clip'])
        optimizer.step()

        # ========================================
        # Logging
        # ========================================
        if epoch % CONFIG['log_every'] == 0:
            print(f"Epoch {epoch:6d} | Loss: {loss.item():.6f}")

        # ========================================
        # Save Checkpoint
        # ========================================
        if epoch % CONFIG['checkpoint_every'] == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss.item(),
                'config': CONFIG,
            }, checkpoint_path)
            if epoch % (CONFIG['checkpoint_every'] * 10) == 0:
                print(f"  -> Checkpoint saved to {checkpoint_path}")

        # ========================================
        # Generate Samples
        # ========================================
        if epoch % CONFIG['sample_every'] == 0 or epoch == 100:
            print(f"  -> Generating samples...")
            model.eval()
            with torch.no_grad():
                # Generate samples from first N classes
                num_samples = min(CONFIG['num_eval_samples'], CONFIG['num_classes'])
                sample_classes = torch.arange(0, num_samples, device=device)

                samples = ddim_sample(
                    model, diffusion,
                    image_size=CONFIG['img_size'],
                    batch_size=num_samples,
                    channels=CONFIG['in_channels'],
                    class_labels=sample_classes,
                    device=device,
                    ddim_steps=CONFIG['ddim_steps']
                )

                # Denormalize
                samples = (samples + 1) / 2

                # Save
                sample_path = os.path.join(CONFIG['sample_dir'], f'samples_epoch_{epoch:06d}.png')
                save_image(samples, sample_path, nrow=4)
                print(f"  -> Saved samples to {sample_path}")

    print("\nTraining complete!")


if __name__ == '__main__':
    main()
