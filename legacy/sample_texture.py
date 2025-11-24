"""
Texture Generation Sampling Script
===================================

Generate textures from trained DiT model with class conditioning.
"""

import torch
from torchvision.utils import save_image
import matplotlib.pyplot as plt
from dit_texture import DiT_Texture, GaussianDiffusion, TextureDataset

def load_model(checkpoint_path, device='cuda'):
    """Load trained texture DiT model"""
    model = DiT_Texture(
        img_size=64,
        patch_size=8,
        in_channels=3,
        hidden_size=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        num_classes=47
    ).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Loaded model from epoch {checkpoint['epoch']}")
    return model


@torch.no_grad()
def generate_specific_textures(model, texture_classes, num_samples_per_class=4, device='cuda'):
    """
    Generate specific texture types
    
    texture_classes: list of class indices or names
    """
    diffusion = GaussianDiffusion(timesteps=1000, beta_schedule='cosine')
    
    # Move diffusion to device
    diffusion.betas = diffusion.betas.to(device)
    diffusion.alphas = diffusion.alphas.to(device)
    diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)
    diffusion.alphas_cumprod_prev = diffusion.alphas_cumprod_prev.to(device)
    diffusion.sqrt_alphas_cumprod = diffusion.sqrt_alphas_cumprod.to(device)
    diffusion.sqrt_one_minus_alphas_cumprod = diffusion.sqrt_one_minus_alphas_cumprod.to(device)
    diffusion.posterior_variance = diffusion.posterior_variance.to(device)
    
    all_samples = []
    all_labels = []
    
    for texture_class in texture_classes:
        # Convert name to index if needed
        if isinstance(texture_class, str):
            texture_class = TextureDataset.CATEGORIES.index(texture_class)
        
        # Generate multiple samples of this class
        labels = torch.full((num_samples_per_class,), texture_class, device=device, dtype=torch.long)
        
        print(f"Generating {num_samples_per_class} samples of '{TextureDataset.CATEGORIES[texture_class]}'...")
        samples, _ = diffusion.sample(
            model,
            image_size=64,
            batch_size=num_samples_per_class,
            channels=3,
            class_labels=labels,
            device=device
        )
        
        samples = (samples + 1) / 2
        samples = torch.clamp(samples, 0, 1)
        
        all_samples.append(samples)
        all_labels.extend([TextureDataset.CATEGORIES[texture_class]] * num_samples_per_class)
    
    all_samples = torch.cat(all_samples, dim=0)
    
    # Save grid
    save_image(all_samples, '/home/claude/specific_textures.png', nrow=num_samples_per_class)
    print(f"Saved to /home/claude/specific_textures.png")
    
    return all_samples, all_labels


@torch.no_grad()
def generate_all_categories(model, device='cuda'):
    """Generate one sample from each texture category"""
    diffusion = GaussianDiffusion(timesteps=1000, beta_schedule='cosine')
    
    # Move diffusion to device
    diffusion.betas = diffusion.betas.to(device)
    diffusion.alphas = diffusion.alphas.to(device)
    diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)
    diffusion.alphas_cumprod_prev = diffusion.alphas_cumprod_prev.to(device)
    diffusion.sqrt_alphas_cumprod = diffusion.sqrt_alphas_cumprod.to(device)
    diffusion.sqrt_one_minus_alphas_cumprod = diffusion.sqrt_one_minus_alphas_cumprod.to(device)
    diffusion.posterior_variance = diffusion.posterior_variance.to(device)
    
    num_classes = len(TextureDataset.CATEGORIES)
    labels = torch.arange(0, num_classes, device=device)
    
    print(f"Generating samples from all {num_classes} categories...")
    samples, _ = diffusion.sample(
        model,
        image_size=64,
        batch_size=num_classes,
        channels=3,
        class_labels=labels,
        device=device
    )
    
    samples = (samples + 1) / 2
    samples = torch.clamp(samples, 0, 1)
    
    # Save with labels
    fig, axes = plt.subplots(6, 8, figsize=(20, 15))
    axes = axes.flatten()
    
    for idx in range(num_classes):
        ax = axes[idx]
        img = samples[idx].cpu().permute(1, 2, 0).numpy()
        ax.imshow(img)
        ax.set_title(TextureDataset.CATEGORIES[idx], fontsize=8)
        ax.axis('off')
    
    # Hide unused subplots
    for idx in range(num_classes, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig('/home/claude/all_texture_categories.png', dpi=150, bbox_inches='tight')
    print("Saved to /home/claude/all_texture_categories.png")


@torch:no_grad()
def make_tileable_texture(model, texture_class, device='cuda'):
    """
    Generate a tileable texture (seamless)
    
    Note: This is a simple version. For truly seamless textures,
    you'd need to train with periodic boundary conditions.
    """
    diffusion = GaussianDiffusion(timesteps=1000, beta_schedule='cosine')
    
    # Move diffusion to device
    diffusion.betas = diffusion.betas.to(device)
    diffusion.alphas = diffusion.alphas.to(device)
    diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)
    diffusion.alphas_cumprod_prev = diffusion.alphas_cumprod_prev.to(device)
    diffusion.sqrt_alphas_cumprod = diffusion.sqrt_alphas_cumprod.to(device)
    diffusion.sqrt_one_minus_alphas_cumprod = diffusion.sqrt_one_minus_alphas_cumprod.to(device)
    diffusion.posterior_variance = diffusion.posterior_variance.to(device)
    
    # Convert name to index if needed
    if isinstance(texture_class, str):
        texture_class = TextureDataset.CATEGORIES.index(texture_class)
    
    labels = torch.tensor([texture_class], device=device)
    
    print(f"Generating tileable '{TextureDataset.CATEGORIES[texture_class]}' texture...")
    sample, _ = diffusion.sample(
        model,
        image_size=64,
        batch_size=1,
        channels=3,
        class_labels=labels,
        device=device
    )
    
    sample = (sample + 1) / 2
    sample = torch.clamp(sample, 0, 1)
    
    # Create a 2x2 tiled version to show tileability
    tiled = torch.cat([
        torch.cat([sample, sample], dim=3),
        torch.cat([sample, sample], dim=3)
    ], dim=2)
    
    save_image(tiled, '/home/claude/tileable_texture.png')
    print("Saved to /home/claude/tileable_texture.png")
    
    return sample


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load model
    checkpoint_path = '/home/claude/texture_dit_epoch_100.pt'
    model = load_model(checkpoint_path, device)
    
    print("\n" + "="*70)
    print("Texture Generation Options")
    print("="*70)
    
    # Option 1: Generate specific textures
    print("\n[1] Generating specific texture types...")
    specific_textures = ['wooden', 'fabric', 'metal', 'stone']
    # Map to actual DTD categories
    texture_map = {
        'wooden': 'grooved',
        'fabric': 'woven',
        'metal': 'studded',
        'stone': 'pitted'
    }
    
    generate_specific_textures(
        model,
        texture_classes=[texture_map[t] for t in specific_textures],
        num_samples_per_class=4,
        device=device
    )
    
    # Option 2: Generate all categories
    print("\n[2] Generating all texture categories...")
    generate_all_categories(model, device)
    
    # Option 3: Generate tileable texture
    print("\n[3] Generating tileable texture...")
    make_tileable_texture(model, 'woven', device)
    
    print("\n" + "="*70)
    print("Done! Check the output images.")
    print("="*70)


if __name__ == '__main__':
    main()