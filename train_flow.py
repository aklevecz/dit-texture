"""
Train DiT with RoPE using Rectified Flow Matching
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.utils import save_image
from torchvision import models
from PIL import Image
import os
from tqdm import tqdm
import csv
from collections import deque
import copy

from dit_texture_rope import DiT_Texture_RoPE
from flow_matching import RectifiedFlow


class PerceptualLoss(torch.nn.Module):
    """VGG-based perceptual loss for texture quality"""
    def __init__(self, device):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features.eval()
        
        # Extract specific layers for multi-scale features
        self.slice1 = torch.nn.Sequential()
        self.slice2 = torch.nn.Sequential()
        self.slice3 = torch.nn.Sequential()
        self.slice4 = torch.nn.Sequential()
        
        for x in range(4):  # relu1_2
            self.slice1.add_module(str(x), vgg[x])
        for x in range(4, 9):  # relu2_2
            self.slice2.add_module(str(x), vgg[x])
        for x in range(9, 16):  # relu3_3
            self.slice3.add_module(str(x), vgg[x])
        for x in range(16, 23):  # relu4_3
            self.slice4.add_module(str(x), vgg[x])
        
        # Move slices to device
        self.slice1 = self.slice1.to(device)
        self.slice2 = self.slice2.to(device)
        self.slice3 = self.slice3.to(device)
        self.slice4 = self.slice4.to(device)
        
        # Freeze parameters
        for param in self.parameters():
            param.requires_grad = False
        
        # VGG normalization - register on correct device
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))
    
    def normalize(self, x):
        # Convert from [-1, 1] to [0, 1]
        x = (x + 1) / 2
        # Apply ImageNet normalization
        return (x - self.mean) / self.std
    
    def forward(self, x, y):
        x = self.normalize(x)
        y = self.normalize(y)
        
        x_relu1 = self.slice1(x)
        x_relu2 = self.slice2(x_relu1)
        x_relu3 = self.slice3(x_relu2)
        x_relu4 = self.slice4(x_relu3)
        
        y_relu1 = self.slice1(y)
        y_relu2 = self.slice2(y_relu1)
        y_relu3 = self.slice3(y_relu2)
        y_relu4 = self.slice4(y_relu3)
        
        # Multi-scale loss with different weights
        loss = 0
        loss += F.mse_loss(x_relu1, y_relu1) * 1.0
        loss += F.mse_loss(x_relu2, y_relu2) * 1.0
        loss += F.mse_loss(x_relu3, y_relu3) * 1.0
        loss += F.mse_loss(x_relu4, y_relu4) * 0.5
        
        return loss


class EMA:
    """Exponential Moving Average for model parameters"""
    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = {}
        self.original = {}
        
        # Register model parameters
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()

    def apply_shadow(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.original[name] = param.data
                param.data = self.shadow[name]

    def restore(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.data = self.original[name]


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
    # Configuration - Flow Matching
    # ========================================
    CONFIG = {
        # Model
        'img_size': 256,
        'patch_size': 16,         # Larger patches for better pattern learning
        'in_channels': 3,
        'hidden_size': 512,       # Back to 512 for capacity
        'depth': 12,
        'num_heads': 8,
        'mlp_ratio': 4.0,
        'num_classes': 47,
        'window_size': 8,        # 8x8 patches per window (128x128 pixels)

        # Training
        'batch_size': 32,        # Increase batch size (patch 16 uses less memory)
        'learning_rate': 1e-3,
        'max_epochs': 2000000,
        'grad_clip': 1.0,
        'mixed_precision': True,
        'ema_decay': 0.9999,
        
        # Perceptual Loss
        'use_perceptual_loss': True,
        'perceptual_weight': 0.1,  # Weight for perceptual loss

        # Data
        'data_path': 'dtd',
        'num_images_per_class': None,

        # Checkpointing
        'checkpoint_dir': 'checkpoints_windowed_fast2', # New dir
        'save_every': 10000,     # Save more frequently (every ~1.5 hours)
        'sample_every': 1000,
        'sample_size': 16,
    }

    print("="*60)
    print("Training DiT with RoPE + Rectified Flow Matching")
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
        num_classes=CONFIG['num_classes'],
        window_size=CONFIG['window_size']
    ).to(device)

    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    # EMA
    ema = EMA(model, decay=CONFIG['ema_decay'])
    
    # ========================================
    # Perceptual Loss
    # ========================================
    perceptual_loss = None
    if CONFIG['use_perceptual_loss']:
        print("\nInitializing perceptual loss (VGG16)...")
        perceptual_loss = PerceptualLoss(device)
        print("Perceptual loss initialized")

    # ========================================
    # Flow Matching
    # ========================================
    flow = RectifiedFlow()

    # ========================================
    # Data
    # ========================================
    transform = transforms.Compose([
        transforms.Resize(CONFIG['img_size']),
        transforms.CenterCrop(CONFIG['img_size']),
        transforms.RandomHorizontalFlip(), # Added augmentation
        transforms.RandomVerticalFlip(),   # Added augmentation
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
    # Optimizer & Scaler
    # ========================================
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'])
    scaler = torch.cuda.amp.GradScaler(enabled=CONFIG['mixed_precision'])

    # ========================================
    # Resume
    # ========================================
    os.makedirs(CONFIG['checkpoint_dir'], exist_ok=True)
    os.makedirs('samples_windowed_fast', exist_ok=True)

    start_step = 0
    checkpoint_files = [f for f in os.listdir(CONFIG['checkpoint_dir']) if f.startswith('dit_fast_step_')]
    checkpoint_files = sorted(checkpoint_files, key=lambda x: int(x.split('_')[-1].replace('.pt', '')))

    if checkpoint_files:
        latest_checkpoint = os.path.join(CONFIG['checkpoint_dir'], checkpoint_files[-1])
        print(f"\nResuming from checkpoint: {latest_checkpoint}")
        checkpoint = torch.load(latest_checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        # Check if ema state dict exists
        if 'ema_state_dict' in checkpoint:
            ema.shadow = checkpoint['ema_state_dict']
        start_step = checkpoint['step']
        print(f"Resuming from step {start_step}")
    else:
        print("\nNo checkpoint found, starting from scratch")

    # ========================================
    # Training Loop
    # ========================================
    loss_log_file = 'training_loss_windowed_fast.csv'
    loss_history = deque(maxlen=1000)
    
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

        # Get Flow Matching batch
        # xt: noisy image at time t
        # t: timestep
        # vt: target velocity (x1 - x0)
        xt, t, vt = flow.get_batch(x0)
        
        # Forward with Mixed Precision
        with torch.cuda.amp.autocast(enabled=CONFIG['mixed_precision']):
            # Model predicts velocity
            v_pred = model(xt, t, y)
            
            # MSE loss on velocity
            mse_loss = F.mse_loss(v_pred, vt)
            
            # Perceptual loss on predicted x0
            if CONFIG['use_perceptual_loss'] and perceptual_loss is not None:
                # Reconstruct predicted x0 from velocity
                # x0_pred = xt - t * v_pred (approximate)
                t_expand = t.view(-1, 1, 1, 1)
                x0_pred = xt - t_expand * v_pred
                
                # Only compute perceptual loss on less noisy samples
                mask = t < 0.1  # Only for t < 0.5
                if mask.any():
                    perc_loss = perceptual_loss(x0_pred[mask], x0[mask])
                    loss = mse_loss + CONFIG['perceptual_weight'] * perc_loss
                else:
                    loss = mse_loss
            else:
                loss = mse_loss

        # Backward
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['grad_clip'])
        scaler.step(optimizer)
        scaler.update()
        
        # Update EMA
        ema.update(model)

        # Logging
        current_loss = loss.item()
        loss_history.append(current_loss)
        
        loss_ma_100 = sum(list(loss_history)[-100:]) / min(len(loss_history), 100)
        loss_ma_1000 = sum(loss_history) / len(loss_history)

        if (step + 1) % 100 == 0:
            csv_writer.writerow([step + 1, current_loss, loss_ma_100, loss_ma_1000])
            csv_file.flush()

        pbar.set_postfix({
            'loss': f"{current_loss:.4f}",
            'ma_100': f"{loss_ma_100:.4f}"
        })
        pbar.update(1)

        # Checkpoint
        if (step + 1) % CONFIG['save_every'] == 0:
            checkpoint = {
                'step': step + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'ema_state_dict': ema.shadow,
                'config': CONFIG
            }
            torch.save(checkpoint, f"{CONFIG['checkpoint_dir']}/dit_fast_step_{step+1}.pt")
            print(f"\nSaved checkpoint at step {step+1}")

        # Sample
        if (step + 1) % CONFIG['sample_every'] == 0:
            # Use EMA for sampling
            ema.apply_shadow(model)
            model.eval()
            
            with torch.no_grad():
                sample_labels = torch.arange(CONFIG['sample_size'], device=device) % CONFIG['num_classes']
                
                # Start from random noise (x1)
                x1 = torch.randn((CONFIG['sample_size'], 3, 256, 256), device=device)
                
                # Euler sampling
                samples = flow.sample_euler(model, x1, steps=25, class_labels=sample_labels)
                
                # Denormalize
                samples = (samples + 1) / 2
                save_image(samples, f'samples_windowed_fast/step_{step+1:07d}.png', nrow=4)
                
            # Restore original weights
            ema.restore(model)
            model.train()

        step += 1

    pbar.close()
    csv_file.close()
    print("\nTraining complete!")


if __name__ == '__main__':
    main()
