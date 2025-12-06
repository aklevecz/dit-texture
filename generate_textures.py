"""
Generate textures using trained class-conditional model
Supports interpolation between categories for novel textures
"""

import torch
import torch.nn as nn
from torchvision.utils import save_image
from PIL import Image
import argparse
from pathlib import Path

from diffusers import (
    AutoencoderKL, 
    UNet2DConditionModel, 
    DDIMScheduler,
    DDPMScheduler,
    EulerAncestralDiscreteScheduler,
    DPMSolverMultistepScheduler,
    PNDMScheduler,
    EulerDiscreteScheduler
)


class CategoryEmbedding(nn.Module):
    """Simple learned embeddings for texture categories"""
    def __init__(self, num_categories, embedding_dim=768):
        super().__init__()
        self.embedding = nn.Embedding(num_categories, embedding_dim)
    
    def forward(self, category_ids):
        emb = self.embedding(category_ids)
        return emb.unsqueeze(1)


CATEGORIES = [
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


def slerp(v0, v1, t):
    """Spherical linear interpolation"""
    v0 = v0 / torch.norm(v0, dim=-1, keepdim=True)
    v1 = v1 / torch.norm(v1, dim=-1, keepdim=True)
    
    dot = (v0 * v1).sum(dim=-1, keepdim=True)
    dot = torch.clamp(dot, -1.0, 1.0)
    
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    
    s0 = torch.sin((1.0 - t) * theta) / sin_theta
    s1 = torch.sin(t * theta) / sin_theta
    
    return s0 * v0 + s1 * v1


@torch.no_grad()
def generate_texture(
    unet,
    vae,
    category_embedding,
    scheduler,
    device,
    category_id=None,
    category_mix=None,
    interpolation_type='linear',
    num_inference_steps=50,
    img_size=512,
    seed=None
):
    """
    Generate a texture
    
    Args:
        category_id: Single category index (0-46)
        category_mix: Dict of {category_id: weight} for mixing categories
        interpolation_type: 'linear' or 'slerp'
    """
    if seed is not None:
        torch.manual_seed(seed)
    
    # Get category embedding
    if category_mix is not None:
        # Mix multiple categories
        emb = None
        total_weight = sum(category_mix.values())
        
        for cat_id, weight in category_mix.items():
            cat_tensor = torch.tensor([cat_id], device=device)
            cat_emb = category_embedding(cat_tensor)
            
            if emb is None:
                emb = cat_emb * (weight / total_weight)
            else:
                emb = emb + cat_emb * (weight / total_weight)
    else:
        # Single category
        category_id = torch.tensor([category_id], device=device)
        emb = category_embedding(category_id)
    
    # Generate latent
    latent_size = img_size // 8
    latents = torch.randn(1, 4, latent_size, latent_size, device=device)
    
    scheduler.set_timesteps(num_inference_steps)
    
    for t in scheduler.timesteps:
        latent_model_input = scheduler.scale_model_input(latents, t)
        noise_pred = unet(latent_model_input, t, emb).sample
        latents = scheduler.step(noise_pred, t, latents).prev_sample
    
    # Decode
    latents = latents / vae.config.scaling_factor
    image = vae.decode(latents).sample
    image = (image + 1) / 2
    image = image.clamp(0, 1)
    
    return image


@torch.no_grad()
def generate_interpolation_grid(
    unet, vae, category_embedding, scheduler, device,
    cat_a_id, cat_b_id, steps=8, img_size=512
):
    """Generate interpolation between two categories"""
    images = []
    
    # Get embeddings for both categories
    cat_a = torch.tensor([cat_a_id], device=device)
    cat_b = torch.tensor([cat_b_id], device=device)
    
    emb_a = category_embedding(cat_a).squeeze(0)  # (1, 768)
    emb_b = category_embedding(cat_b).squeeze(0)  # (1, 768)
    
    for i in range(steps):
        alpha = i / (steps - 1)
        
        # Spherical interpolation
        emb_interp = slerp(emb_a, emb_b, alpha)
        emb_interp = emb_interp.unsqueeze(0)  # (1, 1, 768)
        
        # Generate with same seed for comparison
        torch.manual_seed(42)
        latent_size = img_size // 8
        latents = torch.randn(1, 4, latent_size, latent_size, device=device)
        
        scheduler.set_timesteps(50)
        
        for t in scheduler.timesteps:
            latent_model_input = scheduler.scale_model_input(latents, t)
            noise_pred = unet(latent_model_input, t, emb_interp).sample
            latents = scheduler.step(noise_pred, t, latents).prev_sample
        
        # Decode
        latents = latents / vae.config.scaling_factor
        image = vae.decode(latents).sample
        image = (image + 1) / 2
        image = image.clamp(0, 1)
        images.append(image)
    
    return torch.cat(images, dim=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--category', type=str, help='Category name (e.g., "striped")')
    parser.add_argument('--mix', type=str, help='Mix categories: "striped:0.5,dotted:0.5"')
    parser.add_argument('--interpolate', type=str, help='Interpolate: "striped,dotted"')
    parser.add_argument('--output', type=str, default='generated_texture.png')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--img_size', type=int, default=512)
    parser.add_argument('--sampler', type=str, default='ddim', 
                        choices=['ddim', 'ddpm', 'euler_a', 'euler', 'dpm', 'pndm'],
                        help='Sampler: ddim (training default, fast), ddpm (training noise), euler (stable), euler_a (creative), dpm (fast), pndm (fast)')
    parser.add_argument('--num_samples', type=int, default=1, help='Number of samples to generate per category')
    parser.add_argument('--all_categories', action='store_true', help='Generate samples for all categories')
    parser.add_argument('--output_dir', type=str, default='generated_samples', help='Output directory for batch generation')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load models
    print("Loading models...")
    vae = AutoencoderKL.from_pretrained('runwayml/stable-diffusion-v1-5', subfolder='vae').to(device)
    vae.eval()
    
    unet = UNet2DConditionModel.from_pretrained('runwayml/stable-diffusion-v1-5', subfolder='unet').to(device)
    unet.eval()
    
    category_embedding = CategoryEmbedding(num_categories=47, embedding_dim=768).to(device)
    category_embedding.eval()
    
    # Choose scheduler based on sampler argument
    scheduler_kwargs = {
        'num_train_timesteps': 1000,
        'beta_start': 0.00085,
        'beta_end': 0.012,
        'beta_schedule': 'scaled_linear',
        'clip_sample': False,  # Don't clip latents
        'set_alpha_to_one': False,
        'steps_offset': 0,
        'prediction_type': 'epsilon'  # Predict noise, not velocity
    }
    
    if args.sampler == 'ddim':
        scheduler = DDIMScheduler(**scheduler_kwargs)
    elif args.sampler == 'ddpm':
        scheduler = DDPMScheduler(**scheduler_kwargs)
    elif args.sampler == 'euler':
        scheduler = EulerDiscreteScheduler(**scheduler_kwargs)
    elif args.sampler == 'euler_a':
        scheduler = EulerAncestralDiscreteScheduler(**scheduler_kwargs)
    elif args.sampler == 'dpm':
        scheduler = DPMSolverMultistepScheduler(**scheduler_kwargs)
    elif args.sampler == 'pndm':
        scheduler = PNDMScheduler(**scheduler_kwargs)
    
    print(f"Using sampler: {args.sampler} (training uses DDPM for noise, DDIM for sampling)")
    
    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    print(f"Checkpoint keys: {list(checkpoint.keys())}")
    
    # Load EMA weights if available
    if 'ema_unet' in checkpoint:
        print("Using EMA weights")
        # Convert EMA shadow dict to state dict format
        unet_state_dict = {}
        for name, param in checkpoint['ema_unet'].items():
            unet_state_dict[name] = param.to(device)
        
        embedding_state_dict = {}
        for name, param in checkpoint['ema_embedding'].items():
            embedding_state_dict[name] = param.to(device)
        
        # Load state dicts
        missing_keys_unet, unexpected_keys_unet = unet.load_state_dict(unet_state_dict, strict=False)
        missing_keys_emb, unexpected_keys_emb = category_embedding.load_state_dict(embedding_state_dict, strict=False)
        
        print(f"UNet - Missing: {len(missing_keys_unet)}, Unexpected: {len(unexpected_keys_unet)}")
        print(f"Embedding - Missing: {len(missing_keys_emb)}, Unexpected: {len(unexpected_keys_emb)}")
        
        if missing_keys_emb:
            print(f"WARNING: Missing embedding keys: {missing_keys_emb}")
        if unexpected_keys_emb:
            print(f"WARNING: Unexpected embedding keys: {unexpected_keys_emb}")
    else:
        print("Using regular weights (not EMA)")
        unet.load_state_dict(checkpoint['unet'])
        category_embedding.load_state_dict(checkpoint['category_embedding'])
    
    # Generate based on mode
    if args.all_categories:
        # Generate for all categories
        output_dir = Path(args.output_dir)
        output_dir.mkdir(exist_ok=True)
        
        print(f"Generating {args.num_samples} samples for each of {len(CATEGORIES)} categories...")
        print(f"Output directory: {output_dir}")
        
        for cat_idx, cat_name in enumerate(CATEGORIES):
            cat_dir = output_dir / cat_name
            cat_dir.mkdir(exist_ok=True)
            
            for i in range(args.num_samples):
                seed = args.seed + i if args.seed is not None else None
                image = generate_texture(
                    unet, vae, category_embedding, scheduler, device,
                    category_id=cat_idx,
                    num_inference_steps=args.steps,
                    img_size=args.img_size,
                    seed=seed
                )
                output_path = cat_dir / f"{cat_name}_{i:03d}.png"
                save_image(image, output_path)
            
            print(f"[{cat_idx+1}/{len(CATEGORIES)}] Generated {args.num_samples} samples for '{cat_name}'")
        
        print(f"\nDone! Generated {len(CATEGORIES) * args.num_samples} total images")
        
    elif args.interpolate:
        # Interpolation mode
        cat_a, cat_b = args.interpolate.split(',')
        cat_a_id = CATEGORIES.index(cat_a.strip())
        cat_b_id = CATEGORIES.index(cat_b.strip())
        
        print(f"Generating interpolation: {cat_a} -> {cat_b}")
        images = generate_interpolation_grid(
            unet, vae, category_embedding, scheduler, device,
            cat_a_id, cat_b_id, steps=8, img_size=args.img_size
        )
        save_image(images, args.output, nrow=8)
        print(f"Saved interpolation grid: {args.output}")
        
    elif args.mix:
        # Mix mode
        category_mix = {}
        for item in args.mix.split(','):
            cat, weight = item.split(':')
            cat_id = CATEGORIES.index(cat.strip())
            category_mix[cat_id] = float(weight)
        
        print(f"Generating mixed texture: {args.mix}")
        image = generate_texture(
            unet, vae, category_embedding, scheduler, device,
            category_mix=category_mix,
            num_inference_steps=args.steps,
            img_size=args.img_size,
            seed=args.seed
        )
        save_image(image, args.output)
        print(f"Saved: {args.output}")
        
    else:
        # Single category mode
        if args.category is None:
            print("Error: Must specify --category, --mix, --interpolate, or --all_categories")
            return
        
        cat_id = CATEGORIES.index(args.category)
        
        if args.num_samples > 1:
            # Generate multiple samples
            output_dir = Path(args.output_dir)
            output_dir.mkdir(exist_ok=True)
            
            print(f"Generating {args.num_samples} samples for category: {args.category}")
            
            for i in range(args.num_samples):
                seed = args.seed + i if args.seed is not None else None
                image = generate_texture(
                    unet, vae, category_embedding, scheduler, device,
                    category_id=cat_id,
                    num_inference_steps=args.steps,
                    img_size=args.img_size,
                    seed=seed
                )
                output_path = output_dir / f"{args.category}_{i:03d}.png"
                save_image(image, output_path)
                print(f"Saved [{i+1}/{args.num_samples}]: {output_path}")
        else:
            # Single sample
            print(f"Generating texture: {args.category}")
            image = generate_texture(
                unet, vae, category_embedding, scheduler, device,
                category_id=cat_id,
                num_inference_steps=args.steps,
                img_size=args.img_size,
                seed=args.seed
            )
            save_image(image, args.output)
            print(f"Saved: {args.output}")


if __name__ == '__main__':
    main()
