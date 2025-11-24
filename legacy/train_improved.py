"""
Improved Training with Better Convergence
- Learning rate scheduler
- Exponential Moving Average (EMA)
- Better logging with moving average loss
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
import os
from tqdm import tqdm
from collections import deque
import copy

from dit_texture import DiT_Texture, GaussianDiffusion


class EMA:
    """Exponential Moving Average for model weights"""
    def __init__(self, model, decay=0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}

        # Initialize shadow weights
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        """Update EMA weights"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = self.decay * self.shadow[name] + (1 - self.decay) * param.data

    def apply_shadow(self):
        """Apply EMA weights to model (for inference)"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self):
        """Restore original weights"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]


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
    # Configuration
    CONFIG = {
        # Model
        'img_size': 128,
        'patch_size': 8,
        'in_channels': 3,
        'hidden_size': 384,
        'depth': 8,
        'num_heads': 6,
        'mlp_ratio': 4.0,
        'num_classes': 47,

        # Training
        'batch_size': 16,
        'learning_rate': 1e-4,
        'min_lr': 1e-6,          # NEW: Minimum learning rate
        'lr_warmup_epochs': 5000,  # NEW: Warmup epochs
        'lr_decay_epochs': 500000, # NEW: Decay schedule
        'max_epochs': 2000000,   # Train up to 2M epochs
        'grad_clip': 1.0,

        # EMA
        'use_ema': True,         # NEW: Use EMA
        'ema_decay': 0.9999,

        # Diffusion
        'timesteps': 1000,
        'beta_schedule': 'cosine',

        # Timestep sampling
        'early_timestep_prob': 0.5,
        'early_timestep_max': 400,

        # Logging - NEW: Moving average
        'loss_window': 100,      # Average loss over last 100 steps
        'checkpoint_every': 1000,
        'sample_every': 2000,
        'log_every': 100,
        'num_eval_samples': 16,
        'ddim_steps': 100,

        # Paths
        'data_dir': 'dtd',
        'checkpoint_dir': 'checkpoints',
        'sample_dir': 'samples_128_improved',
        'checkpoint_name': 'dit_texture_128_improved.pt',

        'max_images_per_class': None,
    }

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print("\n" + "="*60)
    print("DiT Texture - IMPROVED TRAINING")
    print("="*60)
    print("Improvements:")
    print("  - Learning rate scheduling with warmup + cosine decay")
    print("  - Exponential Moving Average (EMA) of weights")
    print("  - Moving average loss for smoother logging")
    print("="*60 + "\n")

    os.makedirs(CONFIG['checkpoint_dir'], exist_ok=True)
    os.makedirs(CONFIG['sample_dir'], exist_ok=True)

    # Load dataset
    transform = transforms.Compose([
        transforms.Resize(CONFIG['img_size']),
        transforms.CenterCrop(CONFIG['img_size']),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    all_images, all_labels, categories = load_dataset(
        CONFIG['data_dir'], transform, num_images=CONFIG['max_images_per_class']
    )

    dataset_size = len(all_images)
    all_images = all_images.to(device)
    all_labels = all_labels.to(device)

    # Create model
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

    # Setup training
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'])

    # Learning rate scheduler - Cosine with warmup
    def lr_lambda(epoch):
        if epoch < CONFIG['lr_warmup_epochs']:
            # Linear warmup
            return epoch / CONFIG['lr_warmup_epochs']
        else:
            # Cosine decay
            progress = (epoch - CONFIG['lr_warmup_epochs']) / CONFIG['lr_decay_epochs']
            progress = min(progress, 1.0)
            return CONFIG['min_lr']/CONFIG['learning_rate'] + 0.5 * (1 - CONFIG['min_lr']/CONFIG['learning_rate']) * (1 + torch.cos(torch.tensor(progress * 3.14159)).item())

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # EMA
    ema = EMA(model, decay=CONFIG['ema_decay']) if CONFIG['use_ema'] else None

    # Diffusion
    diffusion = GaussianDiffusion(timesteps=CONFIG['timesteps'], beta_schedule=CONFIG['beta_schedule'])
    diffusion.betas = diffusion.betas.to(device)
    diffusion.alphas = diffusion.alphas.to(device)
    diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)
    diffusion.alphas_cumprod_prev = diffusion.alphas_cumprod_prev.to(device)
    diffusion.sqrt_alphas_cumprod = diffusion.sqrt_alphas_cumprod.to(device)
    diffusion.sqrt_one_minus_alphas_cumprod = diffusion.sqrt_one_minus_alphas_cumprod.to(device)
    diffusion.posterior_variance = diffusion.posterior_variance.to(device)

    # Load checkpoint
    checkpoint_path = os.path.join(CONFIG['checkpoint_dir'], CONFIG['checkpoint_name'])
    start_epoch = 1

    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint...")
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        # Only load scheduler if it exists (for converted checkpoints)
        if checkpoint.get('scheduler_state_dict') is not None:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        else:
            print(f"  No scheduler state found - will use fresh scheduler from epoch {checkpoint['epoch']}")

        # Only load EMA if it exists
        if ema and checkpoint.get('ema_state_dict') is not None:
            ema.shadow = checkpoint['ema_state_dict']
        else:
            print(f"  No EMA state found - initializing EMA from current weights")

        start_epoch = checkpoint['epoch'] + 1
        print(f"Resuming from epoch {start_epoch}\n")

    # Moving average for loss
    loss_history = deque(maxlen=CONFIG['loss_window'])

    print("Starting training...\n")

    for epoch in range(start_epoch, CONFIG['max_epochs'] + 1):
        model.train()

        # Sample batch
        batch_indices = torch.randint(0, dataset_size, (CONFIG['batch_size'],))
        batch_images = all_images[batch_indices]
        batch_labels = all_labels[batch_indices]

        # Weighted timestep sampling
        if torch.rand(1).item() < CONFIG['early_timestep_prob']:
            t = torch.randint(0, CONFIG['early_timestep_max'], (CONFIG['batch_size'],), device=device).long()
        else:
            t = torch.randint(0, CONFIG['timesteps'], (CONFIG['batch_size'],), device=device).long()

        # Forward
        noise = torch.randn_like(batch_images)
        x_noisy = diffusion.q_sample(batch_images, t, noise=noise)
        predicted_noise = model(x_noisy, t, batch_labels)
        loss = F.mse_loss(predicted_noise, noise)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['grad_clip'])
        optimizer.step()
        scheduler.step()

        # Update EMA
        if ema:
            ema.update()

        # Track loss
        loss_history.append(loss.item())
        avg_loss = sum(loss_history) / len(loss_history)

        # Logging
        if epoch % CONFIG['log_every'] == 0:
            current_lr = scheduler.get_last_lr()[0]
            print(f"Epoch {epoch:6d} | Loss: {loss.item():.6f} | Avg Loss: {avg_loss:.6f} | LR: {current_lr:.2e}")

        # Checkpoint
        if epoch % CONFIG['checkpoint_every'] == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'ema_state_dict': ema.shadow if ema else None,
                'loss': avg_loss,
                'config': CONFIG,
            }, checkpoint_path)

        # Generate samples (using EMA model if available)
        if epoch % CONFIG['sample_every'] == 0 or epoch == 100:
            print(f"  -> Generating samples...")

            # Use EMA weights for generation
            if ema:
                ema.apply_shadow()

            model.eval()
            with torch.no_grad():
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

                samples = (samples + 1) / 2
                sample_path = os.path.join(CONFIG['sample_dir'], f'samples_epoch_{epoch:06d}.png')
                save_image(samples, sample_path, nrow=4)
                print(f"  -> Saved to {sample_path}")

            # Restore training weights
            if ema:
                ema.restore()

    print("\nTraining complete!")


if __name__ == '__main__':
    main()
