"""
Utility functions for VAE inference and dataset encoding
"""

import torch
from torchvision import transforms
from torchvision.utils import save_image, make_grid
from PIL import Image
import os
from tqdm import tqdm
import numpy as np

from vae_model import TextureVAE


def load_vae(checkpoint_path, device='cuda'):
    """Load trained VAE from checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint['config']
    
    vae = TextureVAE(
        in_channels=3,
        channels=config['channels'],
        channel_mult=tuple(config['channel_mult']),
        num_res_blocks=config['num_res_blocks'],
        latent_channels=config['latent_channels'],
        dropout=config['dropout']
    ).to(device)
    
    vae.load_state_dict(checkpoint['model'])
    vae.eval()
    
    print(f"Loaded VAE from step {checkpoint['step']}")
    return vae


def encode_image(vae, image_path, device='cuda'):
    """Encode a single image to latent"""
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(256),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        latent = vae.encode_to_latent(image_tensor)
    
    return latent


def decode_latent(vae, latent, device='cuda'):
    """Decode latent to image"""
    with torch.no_grad():
        image = vae.decode(latent)
    return image


def test_reconstruction(vae, image_path, output_path, device='cuda'):
    """Test reconstruction on a single image"""
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(256),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        recon, _, _ = vae(image_tensor, sample_posterior=False)
    
    # Save comparison
    comparison = torch.cat([image_tensor, recon])
    save_image(comparison, output_path, normalize=True, value_range=(-1, 1), nrow=1)
    
    print(f"Saved reconstruction to {output_path}")


def encode_dataset(vae, data_path, output_path, device='cuda'):
    """
    Encode entire dataset to latent space and save as numpy arrays
    
    This is useful for training the diffusion model in latent space
    """
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(256),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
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
    
    os.makedirs(output_path, exist_ok=True)
    
    all_latents = []
    all_labels = []
    
    for class_idx, category in enumerate(tqdm(categories, desc="Encoding categories")):
        category_dir = os.path.join(data_path, 'images', category)
        if not os.path.exists(category_dir):
            continue
        
        img_files = [f for f in os.listdir(category_dir) if f.endswith(('.jpg', '.png'))]
        
        for img_name in tqdm(img_files, desc=f"Encoding {category}", leave=False):
            img_path = os.path.join(category_dir, img_name)
            
            try:
                image = Image.open(img_path).convert('RGB')
                image_tensor = transform(image).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    latent = vae.encode_to_latent(image_tensor)
                
                all_latents.append(latent.cpu().numpy())
                all_labels.append(class_idx)
            except Exception as e:
                print(f"Error encoding {img_path}: {e}")
    
    # Save as numpy arrays
    all_latents = np.concatenate(all_latents, axis=0)
    all_labels = np.array(all_labels)
    
    np.save(os.path.join(output_path, 'latents.npy'), all_latents)
    np.save(os.path.join(output_path, 'labels.npy'), all_labels)
    
    print(f"\nEncoded {len(all_latents)} images")
    print(f"Latents shape: {all_latents.shape}")
    print(f"Saved to {output_path}")


def sample_random_latents(vae, num_samples, output_path, device='cuda'):
    """Sample random latents and decode to images"""
    with torch.no_grad():
        # Sample from standard normal
        z = torch.randn(num_samples, 4, 32, 32).to(device) * vae.latent_scale
        
        # Decode
        images = vae.decode(z)
        
        # Save grid
        grid = make_grid(images, nrow=int(num_samples**0.5), normalize=True, value_range=(-1, 1))
        save_image(grid, output_path)
    
    print(f"Saved random samples to {output_path}")


def interpolate_latents(vae, img1_path, img2_path, num_steps, output_path, device='cuda'):
    """Interpolate between two images in latent space"""
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(256),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # Load images
    img1 = Image.open(img1_path).convert('RGB')
    img2 = Image.open(img2_path).convert('RGB')
    
    img1_tensor = transform(img1).unsqueeze(0).to(device)
    img2_tensor = transform(img2).unsqueeze(0).to(device)
    
    with torch.no_grad():
        # Encode
        z1 = vae.encode_to_latent(img1_tensor)
        z2 = vae.encode_to_latent(img2_tensor)
        
        # Interpolate
        alphas = torch.linspace(0, 1, num_steps).to(device)
        interpolated = []
        
        for alpha in alphas:
            z_interp = (1 - alpha) * z1 + alpha * z2
            img_interp = vae.decode(z_interp)
            interpolated.append(img_interp)
        
        # Stack and save
        interpolated = torch.cat(interpolated, dim=0)
        grid = make_grid(interpolated, nrow=num_steps, normalize=True, value_range=(-1, 1))
        save_image(grid, output_path)
    
    print(f"Saved interpolation to {output_path}")


def main():
    """Test VAE utilities"""
    import argparse
    
    parser = argparse.ArgumentParser(description='VAE Utilities')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to VAE checkpoint')
    parser.add_argument('--mode', type=str, required=True, 
                       choices=['test_recon', 'encode_dataset', 'sample_random', 'interpolate'],
                       help='Mode of operation')
    parser.add_argument('--image', type=str, help='Path to image (for test_recon)')
    parser.add_argument('--image2', type=str, help='Path to second image (for interpolate)')
    parser.add_argument('--data_path', type=str, default='dtd', help='Path to dataset (for encode_dataset)')
    parser.add_argument('--output', type=str, required=True, help='Output path')
    parser.add_argument('--num_samples', type=int, default=16, help='Number of samples (for sample_random)')
    parser.add_argument('--num_steps', type=int, default=10, help='Number of interpolation steps')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    
    args = parser.parse_args()
    
    # Load VAE
    print(f"Loading VAE from {args.checkpoint}")
    vae = load_vae(args.checkpoint, device=args.device)
    
    # Execute mode
    if args.mode == 'test_recon':
        if not args.image:
            print("Error: --image required for test_recon mode")
            return
        test_reconstruction(vae, args.image, args.output, device=args.device)
    
    elif args.mode == 'encode_dataset':
        encode_dataset(vae, args.data_path, args.output, device=args.device)
    
    elif args.mode == 'sample_random':
        sample_random_latents(vae, args.num_samples, args.output, device=args.device)
    
    elif args.mode == 'interpolate':
        if not args.image or not args.image2:
            print("Error: --image and --image2 required for interpolate mode")
            return
        interpolate_latents(vae, args.image, args.image2, args.num_steps, args.output, device=args.device)


if __name__ == '__main__':
    main()
