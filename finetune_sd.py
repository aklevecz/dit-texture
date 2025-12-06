"""
Fine-tune Stable Diffusion 1.5 on DTD Textures - Class Conditional
Uses category embeddings instead of text encoder for faster training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
import os
from tqdm import tqdm
import csv
from pathlib import Path
import json

from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler, DDIMScheduler
from accelerate import Accelerator
from copy import deepcopy


class CategoryEmbedding(nn.Module):
    """Simple learned embeddings for texture categories"""
    def __init__(self, num_categories, embedding_dim=768):
        super().__init__()
        self.embedding = nn.Embedding(num_categories, embedding_dim)
        # Initialize with small random values
        nn.init.normal_(self.embedding.weight, std=0.01)
    
    def forward(self, category_ids):
        """
        Args:
            category_ids: (batch_size,) tensor of category indices
        Returns:
            embeddings: (batch_size, 1, embedding_dim) to match text encoder output shape
        """
        emb = self.embedding(category_ids)  # (batch_size, embedding_dim)
        return emb.unsqueeze(1)  # (batch_size, 1, embedding_dim)


class TextureDataset(Dataset):
    """DTD Texture Dataset with category indices"""
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir) / 'images'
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
        
        self.category_to_idx = {cat: idx for idx, cat in enumerate(self.categories)}
        
        # Collect all images
        self.samples = []
        for category in self.categories:
            category_dir = self.root_dir / category
            if category_dir.exists():
                for img_path in category_dir.glob('*.jpg'):
                    self.samples.append((img_path, self.category_to_idx[category]))
        
        print(f"Loaded {len(self.samples)} texture images from {len(self.categories)} categories")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, category_idx = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, category_idx


class EMA:
    """Exponential Moving Average for model weights"""
    def __init__(self, model, decay=0.9999, device=None):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self.device = device
        
        # Initialize shadow weights
        for name, param in model.named_parameters():
            if param.requires_grad:
                shadow = param.data.clone()
                if device is not None:
                    shadow = shadow.to(device)
                self.shadow[name] = shadow
    
    def update(self):
        """Update EMA weights"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param_data = param.data.to(self.shadow[name].device)
                self.shadow[name] = self.decay * self.shadow[name] + (1 - self.decay) * param_data
    
    def apply_shadow(self):
        """Apply EMA weights to model (for inference)"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name].to(param.device)
    
    def restore(self):
        """Restore original weights (after inference)"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


def main():
    # ========================================
    # Configuration
    # ========================================
    CONFIG = {
        # Model
        'pretrained_model': 'runwayml/stable-diffusion-v1-5',
        'img_size': 256,
        'num_categories': 47,  # DTD has 47 texture categories
        'embedding_dim': 768,  # Match CLIP's dimension
        
        # Training
        'batch_size': 12,
        'gradient_accumulation_steps': 4,
        'learning_rate': 1e-4,  # 10x base - aggressive override of SD biases
        'embedding_lr': 1e-2,  # 10x higher - learn texture embeddings fast
        'max_steps': 10000,
        'warmup_steps': 100,  # Shorter warmup for faster adaptation
        'grad_clip': 1.0,
        
        # Noise schedule
        'num_train_timesteps': 1000,
        'beta_start': 0.00085,
        'beta_end': 0.012,
        'beta_schedule': 'scaled_linear',
        
        # Data
        'data_path': 'dtd',
        'num_workers': 4,
        
        # Checkpointing
        'checkpoint_dir': 'checkpoints_sd_class_256',
        'save_every': 1000,
        'sample_every': 200,
        'log_every': 50,
        
        # Performance
        'mixed_precision': 'fp16',
        'gradient_checkpointing': True,
        'use_xformers': True,
        'ema_decay': 0.9999,
    }
    
    print("="*60)
    print("Fine-tuning Stable Diffusion 1.5 - Class Conditional")
    print("="*60)
    for k, v in CONFIG.items():
        print(f"{k:30s}: {v}")
    print("="*60)
    
    # ========================================
    # Setup Accelerator
    # ========================================
    accelerator = Accelerator(
        mixed_precision=CONFIG['mixed_precision'],
        gradient_accumulation_steps=CONFIG['gradient_accumulation_steps'],
    )
    
    device = accelerator.device
    print(f"\nDevice: {device}")
    print(f"Mixed precision: {CONFIG['mixed_precision']}")
    
    # Create directories
    os.makedirs(CONFIG['checkpoint_dir'], exist_ok=True)
    os.makedirs('samples_sd_class_256', exist_ok=True)
    
    # Save config
    if accelerator.is_main_process:
        with open(os.path.join(CONFIG['checkpoint_dir'], 'config.json'), 'w') as f:
            json.dump(CONFIG, f, indent=2)
    
    # ========================================
    # Load Pretrained Models
    # ========================================
    print("\nLoading pretrained Stable Diffusion 1.5...")
    
    # VAE (frozen)
    vae = AutoencoderKL.from_pretrained(
        CONFIG['pretrained_model'],
        subfolder='vae'
    )
    vae.requires_grad_(False)
    vae.eval()
    
    # UNet (trainable)
    unet = UNet2DConditionModel.from_pretrained(
        CONFIG['pretrained_model'],
        subfolder='unet'
    )
    
    # Enable gradient checkpointing
    if CONFIG['gradient_checkpointing']:
        unet.enable_gradient_checkpointing()
    
    # Enable xformers
    if CONFIG['use_xformers']:
        try:
            unet.enable_xformers_memory_efficient_attention()
            print("xformers memory-efficient attention enabled")
        except Exception as e:
            print(f"Could not enable xformers: {e}")
    
    # Category embedding (trainable)
    category_embedding = CategoryEmbedding(
        num_categories=CONFIG['num_categories'],
        embedding_dim=CONFIG['embedding_dim']
    )
    
    print(f"UNet parameters: {sum(p.numel() for p in unet.parameters() if p.requires_grad):,}")
    print(f"Category embedding parameters: {sum(p.numel() for p in category_embedding.parameters()):,}")
    
    # ========================================
    # Noise Scheduler
    # ========================================
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=CONFIG['num_train_timesteps'],
        beta_start=CONFIG['beta_start'],
        beta_end=CONFIG['beta_end'],
        beta_schedule=CONFIG['beta_schedule'],
    )
    
    sample_scheduler = DDIMScheduler(
        num_train_timesteps=CONFIG['num_train_timesteps'],
        beta_start=CONFIG['beta_start'],
        beta_end=CONFIG['beta_end'],
        beta_schedule=CONFIG['beta_schedule'],
    )
    
    # ========================================
    # Dataset
    # ========================================
    transform = transforms.Compose([
        transforms.Resize(CONFIG['img_size']),
        transforms.CenterCrop(CONFIG['img_size']),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    
    dataset = TextureDataset(CONFIG['data_path'], transform=transform)
    dataloader = DataLoader(
        dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=True,
        num_workers=CONFIG['num_workers'],
        pin_memory=True,
        drop_last=True
    )
    
    # ========================================
    # Optimizer
    # ========================================
    # Different learning rates for UNet and embeddings
    optimizer = torch.optim.AdamW([
        {'params': unet.parameters(), 'lr': CONFIG['learning_rate']},
        {'params': category_embedding.parameters(), 'lr': CONFIG['embedding_lr']}
    ], betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8)
    
    # Learning rate scheduler
    from torch.optim.lr_scheduler import LambdaLR
    
    def lr_lambda(step):
        if step < CONFIG['warmup_steps']:
            return step / CONFIG['warmup_steps']
        return 1.0
    
    lr_scheduler = LambdaLR(optimizer, lr_lambda)
    
    # ========================================
    # Prepare for distributed training
    # ========================================
    unet, category_embedding, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        unet, category_embedding, optimizer, dataloader, lr_scheduler
    )
    
    # ========================================
    # EMA (after accelerator.prepare)
    # ========================================
    ema_unet = EMA(unet, decay=CONFIG['ema_decay'], device=device)
    ema_embedding = EMA(category_embedding, decay=CONFIG['ema_decay'], device=device)
    print(f"EMA initialized with decay: {CONFIG['ema_decay']}")
    
    # Move VAE to device
    vae.to(device)
    
    # ========================================
    # Resume from checkpoint
    # ========================================
    start_step = 0
    
    # Find latest checkpoint
    checkpoint_dir_path = Path(CONFIG['checkpoint_dir'])
    checkpoints = sorted(checkpoint_dir_path.glob('checkpoint_step_*.pt'))
    
    if checkpoints:
        # Try loading from the latest checkpoint, fall back if corrupted
        for checkpoint_path in reversed(checkpoints):
            try:
                print(f"\nLoading checkpoint: {checkpoint_path}")
                checkpoint = torch.load(checkpoint_path, map_location='cpu')
                
                # Load model weights (unwrap to get the actual model from accelerator)
                accelerator.unwrap_model(unet).load_state_dict(checkpoint['unet'])
                accelerator.unwrap_model(category_embedding).load_state_dict(checkpoint['category_embedding'])
                
                # Load optimizer state (optimizer is already wrapped by accelerator)
                optimizer.load_state_dict(checkpoint['optimizer'])
                
                start_step = checkpoint['step']
                
                # Load EMA
                ema_unet.shadow = checkpoint['ema_unet']
                ema_embedding.shadow = checkpoint['ema_embedding']
                
                print(f"Resumed from step {start_step}")
                break
            except Exception as e:
                print(f"Failed to load {checkpoint_path}: {e}")
                continue
    
    # ========================================
    # Training Loop
    # ========================================
    print("\nStarting training...")
    
    csv_path = os.path.join(CONFIG['checkpoint_dir'], 'training_log.csv')
    if accelerator.is_main_process:
        csv_exists = os.path.exists(csv_path)
        csv_file = open(csv_path, 'a', newline='')
        csv_writer = csv.writer(csv_file)
        
        if not csv_exists:
            csv_writer.writerow(['step', 'loss', 'lr'])
    
    unet.train()
    category_embedding.train()
    global_step = start_step
    
    pbar = tqdm(total=CONFIG['max_steps'], initial=start_step,
                desc="Training", disable=not accelerator.is_main_process)
    
    while global_step < CONFIG['max_steps']:
        for images, category_ids in dataloader:
            if global_step >= CONFIG['max_steps']:
                break
            
            with accelerator.accumulate(unet):
                # Encode images to latent space
                with torch.no_grad():
                    latents = vae.encode(images).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor
                
                # Get category embeddings
                category_ids = category_ids.to(device)
                category_emb = category_embedding(category_ids)
                
                # Sample noise
                noise = torch.randn_like(latents)
                
                # Sample random timesteps
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps,
                    (latents.shape[0],),
                    device=device
                ).long()
                
                # Add noise to latents
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                
                # Predict noise
                noise_pred = unet(noisy_latents, timesteps, category_emb).sample
                
                # MSE loss
                loss = F.mse_loss(noise_pred, noise)
                
                # Backward
                accelerator.backward(loss)
                
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(
                        list(unet.parameters()) + list(category_embedding.parameters()),
                        CONFIG['grad_clip']
                    )
                
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
            
            # Update progress
            if accelerator.sync_gradients:
                # Update EMA
                ema_unet.update()
                ema_embedding.update()
                
                global_step += 1
                pbar.update(1)
                
                # Logging
                if global_step % CONFIG['log_every'] == 0 and accelerator.is_main_process:
                    pbar.set_postfix({
                        'loss': f"{loss.item():.4f}",
                        'lr': f"{optimizer.param_groups[0]['lr']:.2e}"
                    })
                    csv_writer.writerow([global_step, loss.item(), optimizer.param_groups[0]['lr']])
                    csv_file.flush()
                
                # Save checkpoint
                if global_step % CONFIG['save_every'] == 0 and accelerator.is_main_process:
                    checkpoint_path = os.path.join(
                        CONFIG['checkpoint_dir'],
                        f'checkpoint_step_{global_step}.pt'
                    )
                    torch.save({
                        'unet': accelerator.unwrap_model(unet).state_dict(),
                        'category_embedding': accelerator.unwrap_model(category_embedding).state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'step': global_step,
                        'ema_unet': ema_unet.shadow,
                        'ema_embedding': ema_embedding.shadow,
                    }, checkpoint_path)
                    print(f"\nSaved checkpoint: {checkpoint_path}")
                
                # Generate samples
                if global_step % CONFIG['sample_every'] == 0 and accelerator.is_main_process:
                    # Use EMA weights
                    ema_unet.apply_shadow()
                    ema_embedding.apply_shadow()
                    
                    generate_samples(
                        unet, vae, category_embedding,
                        sample_scheduler, device, global_step,
                        CONFIG['img_size'], dataset.categories
                    )
                    
                    ema_unet.restore()
                    ema_embedding.restore()
    
    # Final checkpoint
    if accelerator.is_main_process:
        checkpoint_path = os.path.join(
            CONFIG['checkpoint_dir'],
            f'checkpoint_step_{global_step}_final.pt'
        )
        torch.save({
            'unet': accelerator.unwrap_model(unet).state_dict(),
            'category_embedding': accelerator.unwrap_model(category_embedding).state_dict(),
            'optimizer': optimizer.state_dict(),
            'step': global_step,
            'ema_unet': ema_unet.shadow,
            'ema_embedding': ema_embedding.shadow,
        }, checkpoint_path)
        print(f"\nSaved final checkpoint: {checkpoint_path}")
        csv_file.close()
    
    pbar.close()
    print("\nTraining complete!")


@torch.no_grad()
def generate_samples(unet, vae, category_embedding, scheduler, device, step, img_size, categories, samples_dir='samples_sd_class_256'):
    """Generate sample images"""
    unet.eval()
    category_embedding.eval()
    
    # Sample 8 different categories
    sample_categories = ['striped', 'dotted', 'woven', 'cracked', 
                        'marbled', 'crystalline', 'bumpy', 'swirly']
    category_ids = torch.tensor([categories.index(cat) for cat in sample_categories], device=device)
    
    # Get embeddings
    category_emb = category_embedding(category_ids)
    
    # Generate
    latent_size = img_size // 8
    latents = torch.randn(len(category_ids), 4, latent_size, latent_size, device=device)
    
    scheduler.set_timesteps(50)
    
    for t in scheduler.timesteps:
        latent_model_input = scheduler.scale_model_input(latents, t)
        noise_pred = unet(latent_model_input, t, category_emb).sample
        latents = scheduler.step(noise_pred, t, latents).prev_sample
    
    # Decode
    latents = latents / vae.config.scaling_factor
    images = vae.decode(latents).sample
    images = (images + 1) / 2
    images = images.clamp(0, 1)
    
    # Save with labels
    save_path = os.path.join(samples_dir, f'step_{step:06d}.png')
    
    # Add text labels to images
    from PIL import Image, ImageDraw, ImageFont
    import torchvision.transforms.functional as TF
    
    # Convert to PIL images
    pil_images = []
    for i, img in enumerate(images):
        pil_img = TF.to_pil_image(img.cpu())
        draw = ImageDraw.Draw(pil_img)
        
        # Add category label at top
        label = sample_categories[i]
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        except:
            font = ImageFont.load_default()
        
        # Draw text with background
        bbox = draw.textbbox((0, 0), label, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        # Center text at top
        x = (pil_img.width - text_width) // 2
        y = 5
        
        # Draw black background rectangle
        draw.rectangle([x-2, y-2, x+text_width+2, y+text_height+2], fill='black')
        # Draw white text
        draw.text((x, y), label, fill='white', font=font)
        
        pil_images.append(pil_img)
    
    # Convert back to tensor and save
    labeled_images = torch.stack([TF.to_tensor(img) for img in pil_images])
    save_image(labeled_images, save_path, nrow=4)
    print(f"\nSaved samples: {save_path}")
    print(f"Categories: {', '.join(sample_categories)}")
    
    unet.train()
    category_embedding.train()


if __name__ == '__main__':
    main()
