"""
Train VAE on Texture Dataset
"""

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image, make_grid
from PIL import Image
import os
from tqdm import tqdm
import csv
from collections import deque
import json

from vae_model import TextureVAE


class LPIPS(torch.nn.Module):
    """Proper multi-scale perceptual loss using VGG16 features"""
    def __init__(self, device):
        super().__init__()
        from torchvision import models
        
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features.eval()
        
        # Extract features at multiple scales for better texture quality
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
        
        self.slice1 = self.slice1.to(device)
        self.slice2 = self.slice2.to(device)
        self.slice3 = self.slice3.to(device)
        self.slice4 = self.slice4.to(device)
        
        for param in self.parameters():
            param.requires_grad = False
        
        # Normalization for VGG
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
        
        # Extract multi-scale features
        x_relu1 = self.slice1(x)
        x_relu2 = self.slice2(x_relu1)
        x_relu3 = self.slice3(x_relu2)
        x_relu4 = self.slice4(x_relu3)
        
        y_relu1 = self.slice1(y)
        y_relu2 = self.slice2(y_relu1)
        y_relu3 = self.slice3(y_relu2)
        y_relu4 = self.slice4(y_relu3)
        
        # Multi-scale loss with balanced weights
        loss = 0
        loss += F.mse_loss(x_relu1, y_relu1) * 1.0  # Low-level features
        loss += F.mse_loss(x_relu2, y_relu2) * 1.0  # Mid-level features
        loss += F.mse_loss(x_relu3, y_relu3) * 1.0  # High-level features
        loss += F.mse_loss(x_relu4, y_relu4) * 1.0  # Semantic features
        
        return loss


class TextureDataset(Dataset):
    """DTD Texture Dataset"""
    def __init__(self, root_dir, transform=None, num_images_per_class=None):
        self.root_dir = root_dir
        self.transform = transform
        
        self.categories = [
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
        
        self.image_paths = []
        self.labels = []
        
        for class_idx, category in enumerate(self.categories):
            category_dir = os.path.join(root_dir, 'images', category)
            if not os.path.exists(category_dir):
                continue
            
            img_files = [f for f in os.listdir(category_dir) if f.endswith(('.jpg', '.png'))]
            
            if num_images_per_class:
                img_files = img_files[:num_images_per_class]
            
            for img_name in img_files:
                img_path = os.path.join(category_dir, img_name)
                self.image_paths.append(img_path)
                self.labels.append(class_idx)
        
        print(f"Loaded {len(self.image_paths)} images across {len(self.categories)} categories")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, self.labels[idx]


class EMA:
    """Exponential Moving Average"""
    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = {}
        self.original = {}
        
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
                self.original[name] = param.data.clone()
                param.data = self.shadow[name].clone()
    
    def restore(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.data = self.original[name].clone()


def adaptive_weight(nll_loss, g_loss, last_layer):
    """Calculate adaptive weight for GAN/perceptual loss"""
    nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
    g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
    
    d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
    d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
    return d_weight


def kl_divergence(mean, logvar):
    """KL divergence between posterior and prior with numerical stability"""
    # Clamp logvar to prevent numerical instability
    logvar = torch.clamp(logvar, -30.0, 20.0)
    kl = -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp())
    # Check for NaN/Inf and return 0 if found
    if torch.isnan(kl) or torch.isinf(kl):
        return torch.tensor(0.0, device=mean.device)
    return kl


def main():
    # ========================================
    # Configuration
    # ========================================
    CONFIG = {
        # Model (optimized for speed)
        'img_size': 256,
        'channels': 128,              # Reduced from 128 (smaller model)
        'channel_mult': (1, 2, 4, 4),
        'num_res_blocks': 2,         # Reduced from 2 (2x faster)
        'latent_channels': 16,
        'dropout': 0.0,
        
        # Training
        'batch_size':38,            # Increase to 48-64 if you have VRAM
        'learning_rate': 1e-4,       # Increased for faster convergence
        'max_steps': 500000,
        'warmup_steps': 1000,
        'grad_clip': 1.0,
        'ema_decay': 0.9999,
        'compile_model': False,      # Disabled - causes CUDA graph issues with dynamic shapes
        
        # Loss weights
        'kl_weight': 1e-6,           # Reduced further for stability
        'perceptual_weight': 1.0,    # Full weight for proper perceptual loss
        'use_perceptual_loss': True,
        'use_adaptive_weight': True, # Enable adaptive weighting for better balance
        'adaptive_weight_start': 5000,
        'compute_perceptual_every': 1,  # Always compute for best quality
        
        # Data
        'data_path': 'dtd',
        'num_images_per_class': None,
        'num_workers': 12,
        'prefetch_factor': 4,        # NEW: Prefetch batches
        'persistent_workers': True,  # NEW: Keep workers alive
        
        # Checkpointing
        'checkpoint_dir': 'checkpoints_vae',
        'save_every': 1000,
        'sample_every': 200,
        'log_every': 50,
        'sample_size': 16,
        
        # Performance
        'mixed_precision': True,     # NEW: Use AMP for 2x speedup
        'tf32': True,                # NEW: Use TF32 on Ampere GPUs
    }
    
    print("="*60)
    print("Training Texture VAE")
    print("="*60)
    for k, v in CONFIG.items():
        print(f"{k:25s}: {v}")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # Enable TF32 on Ampere GPUs for speedup
    if CONFIG['tf32'] and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("TF32 enabled for faster training")
    
    # Create directories
    os.makedirs(CONFIG['checkpoint_dir'], exist_ok=True)
    os.makedirs('samples_vae', exist_ok=True)
    
    # Save config
    with open(os.path.join(CONFIG['checkpoint_dir'], 'config.json'), 'w') as f:
        json.dump(CONFIG, f, indent=2)
    
    # ========================================
    # Model
    # ========================================
    vae = TextureVAE(
        in_channels=3,
        channels=CONFIG['channels'],
        channel_mult=CONFIG['channel_mult'],
        num_res_blocks=CONFIG['num_res_blocks'],
        latent_channels=CONFIG['latent_channels'],
        dropout=CONFIG['dropout']
    ).to(device)
    
    print(f"\nVAE parameters: {sum(p.numel() for p in vae.parameters()):,}")
    
    # Compile model for speedup (PyTorch 2.0+)
    if CONFIG['compile_model']:
        try:
            print("Compiling model with torch.compile()...")
            vae = torch.compile(vae, mode='reduce-overhead')
            print("Model compiled successfully (expect ~20-30% speedup)")
        except Exception as e:
            print(f"Could not compile model: {e}")
            print("Continuing without compilation...")
    
    # EMA
    ema = EMA(vae, decay=CONFIG['ema_decay'])
    
    # Perceptual loss
    perceptual_loss = None
    if CONFIG['use_perceptual_loss']:
        print("\nInitializing proper multi-scale perceptual loss (VGG16)...")
        perceptual_loss = LPIPS(device)
        print("Using 4-layer perceptual loss for high-quality texture reconstruction")
    else:
        print("\nSkipping perceptual loss (faster training, may reduce quality)")
    
    # Optimizer
    optimizer = torch.optim.AdamW(vae.parameters(), lr=CONFIG['learning_rate'], betas=(0.9, 0.999), weight_decay=0.01)
    
    # ========================================
    # Data
    # ========================================
    transform = transforms.Compose([
        transforms.Resize(CONFIG['img_size']),
        transforms.CenterCrop(CONFIG['img_size']),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    dataset = TextureDataset(
        CONFIG['data_path'],
        transform=transform,
        num_images_per_class=CONFIG['num_images_per_class']
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=True,
        num_workers=CONFIG['num_workers'],
        pin_memory=True,
        drop_last=True,
        prefetch_factor=CONFIG['prefetch_factor'] if CONFIG['num_workers'] > 0 else None,
        persistent_workers=CONFIG['persistent_workers'] if CONFIG['num_workers'] > 0 else False
    )
    
    # ========================================
    # Resume from checkpoint
    # ========================================
    start_step = 0
    checkpoint_files = [f for f in os.listdir(CONFIG['checkpoint_dir']) if f.startswith('vae_step_') and f.endswith('.pt')]
    
    if checkpoint_files:
        latest_checkpoint = max(checkpoint_files, key=lambda x: int(x.split('_')[2].split('.')[0]))
        checkpoint_path = os.path.join(CONFIG['checkpoint_dir'], latest_checkpoint)
        print(f"\nLoading checkpoint: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=device)
        vae.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        ema.shadow = checkpoint['ema']
        start_step = checkpoint['step']
        
        print(f"Resumed from step {start_step}")
    
    # ========================================
    # Training Loop
    # ========================================
    print("\nStarting training...")
    
    csv_path = os.path.join(CONFIG['checkpoint_dir'], 'training_log.csv')
    csv_exists = os.path.exists(csv_path)
    csv_file = open(csv_path, 'a', newline='')
    csv_writer = csv.writer(csv_file)
    
    if not csv_exists:
        csv_writer.writerow(['step', 'recon_loss', 'perceptual_loss', 'kl_loss', 'total_loss', 'adaptive_weight'])
    
    vae.train()
    global_step = start_step
    
    # Mixed precision training
    scaler = torch.cuda.amp.GradScaler() if CONFIG['mixed_precision'] else None
    if CONFIG['mixed_precision']:
        print("Mixed precision training enabled (AMP)")
    
    # Moving averages for logging
    loss_window = deque(maxlen=CONFIG['log_every'])
    recon_window = deque(maxlen=CONFIG['log_every'])
    percep_window = deque(maxlen=CONFIG['log_every'])
    kl_window = deque(maxlen=CONFIG['log_every'])
    
    pbar = tqdm(total=CONFIG['max_steps'], initial=start_step, desc="Training")
    
    while global_step < CONFIG['max_steps']:
        for images, _ in dataloader:
            if global_step >= CONFIG['max_steps']:
                break
            
            images = images.to(device)
            
            # Mixed precision forward pass
            with torch.cuda.amp.autocast(enabled=CONFIG['mixed_precision']):
                # Forward pass
                recon, mean, logvar = vae(images, sample_posterior=True)
                
                # Check for NaN in reconstructions
                if torch.isnan(recon).any():
                    print(f"\nWARNING: NaN detected in reconstruction at step {global_step}")
                    print(f"Mean range: [{mean.min().item():.4f}, {mean.max().item():.4f}]")
                    print(f"Logvar range: [{logvar.min().item():.4f}, {logvar.max().item():.4f}]")
                    continue
                
                # Reconstruction loss (L1 + L2)
                recon_loss_l1 = F.l1_loss(recon, images)
                recon_loss_l2 = F.mse_loss(recon, images)
                recon_loss = recon_loss_l1 + recon_loss_l2
                
                # Check for NaN in reconstruction loss
                if torch.isnan(recon_loss):
                    print(f"\nWARNING: NaN in reconstruction loss at step {global_step}")
                    continue
                
                # Perceptual loss (optional, compute less frequently if desired)
                if CONFIG['use_perceptual_loss'] and (global_step % CONFIG['compute_perceptual_every'] == 0):
                    p_loss = perceptual_loss(recon, images)
                else:
                    p_loss = torch.tensor(0.0, device=device)
                
                # KL divergence
                kl_loss = kl_divergence(mean, logvar) / images.numel()
                
                # Adaptive weight for perceptual loss
                if CONFIG['use_adaptive_weight'] and CONFIG['use_perceptual_loss'] and global_step >= CONFIG['adaptive_weight_start']:
                    last_layer = vae.get_last_layer()
                    adapt_weight = adaptive_weight(recon_loss, p_loss, last_layer)
                else:
                    adapt_weight = torch.tensor(1.0)
                
                # Total loss
                loss = recon_loss + CONFIG['kl_weight'] * kl_loss
                
                if CONFIG['use_perceptual_loss'] and (global_step % CONFIG['compute_perceptual_every'] == 0):
                    loss = loss + adapt_weight * CONFIG['perceptual_weight'] * p_loss
            
            # Backward with mixed precision
            optimizer.zero_grad()
            if CONFIG['mixed_precision']:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(vae.parameters(), CONFIG['grad_clip'])
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(vae.parameters(), CONFIG['grad_clip'])
                optimizer.step()
            
            # Update EMA
            ema.update(vae)
            
            # Logging
            loss_window.append(loss.item())
            recon_window.append(recon_loss.item())
            percep_window.append(p_loss.item())
            kl_window.append(kl_loss.item())
            
            if global_step % CONFIG['log_every'] == 0:
                avg_loss = sum(loss_window) / len(loss_window)
                avg_recon = sum(recon_window) / len(recon_window)
                avg_percep = sum(percep_window) / len(percep_window)
                avg_kl = sum(kl_window) / len(kl_window)
                
                pbar.set_postfix({
                    'loss': f'{avg_loss:.4f}',
                    'recon': f'{avg_recon:.4f}',
                    'percep': f'{avg_percep:.4f}',
                    'kl': f'{avg_kl:.6f}',
                    'weight': f'{adapt_weight.item():.2f}'
                })
                
                csv_writer.writerow([
                    global_step,
                    avg_recon,
                    avg_percep,
                    avg_kl,
                    avg_loss,
                    adapt_weight.item()
                ])
                csv_file.flush()
            
            # Sample images
            if global_step % CONFIG['sample_every'] == 0:
                vae.eval()
                with torch.no_grad():
                    # Use EMA model for sampling
                    ema.apply_shadow(vae)
                    
                    # Get sample batch
                    sample_images = images[:CONFIG['sample_size']]
                    
                    # Reconstruct without sampling
                    recon_mean, _, _ = vae(sample_images, sample_posterior=False)
                    
                    # Create comparison grid
                    comparison = torch.cat([sample_images, recon_mean])
                    grid = make_grid(comparison, nrow=CONFIG['sample_size'], normalize=True, value_range=(-1, 1))
                    
                    save_image(grid, f'samples_vae/step_{global_step:07d}.png')
                    
                    ema.restore(vae)
                
                vae.train()
            
            # Save checkpoint
            if global_step % CONFIG['save_every'] == 0 and global_step > 0:
                ema.apply_shadow(vae)
                
                checkpoint = {
                    'step': global_step,
                    'model': vae.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'ema': ema.shadow,
                    'config': CONFIG
                }
                
                checkpoint_path = os.path.join(CONFIG['checkpoint_dir'], f'vae_step_{global_step:07d}.pt')
                torch.save(checkpoint, checkpoint_path)
                print(f"\nSaved checkpoint: {checkpoint_path}")
                
                ema.restore(vae)
            
            global_step += 1
            pbar.update(1)
    
    pbar.close()
    csv_file.close()
    
    print("\n" + "="*60)
    print("Training complete!")
    print("="*60)


if __name__ == '__main__':
    main()
