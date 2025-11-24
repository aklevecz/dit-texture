"""
Generate large textures using Tiled Diffusion (MultiDiffusion) with Flow Matching.
"""

import torch
import torch.nn.functional as F
from torchvision.utils import save_image
import math
import argparse
from tqdm import tqdm

from dit_texture_rope import DiT_Texture_RoPE
from flow_matching import RectifiedFlow

def get_views(height, width, window_size=256, stride=128):
    """
    Generate a list of views (crops) covering the image.
    Returns list of (h_start, h_end, w_start, w_end).
    """
    h_steps = (height - window_size) // stride + 1
    w_steps = (width - window_size) // stride + 1
    
    views = []
    for h in range(h_steps):
        for w in range(w_steps):
            h_start = h * stride
            w_start = w * stride
            h_end = h_start + window_size
            w_end = w_start + window_size
            views.append((h_start, h_end, w_start, w_end))
            
    # Handle edges if they don't fit perfectly (though we usually pick H/W to match stride)
    if (height - window_size) % stride != 0:
        h_start = height - window_size
        for w in range(w_steps):
            w_start = w * stride
            views.append((h_start, height, w_start, w_start + window_size))
            
    if (width - window_size) % stride != 0:
        w_start = width - window_size
        for h in range(h_steps):
            h_start = h * stride
            views.append((h_start, h_start + window_size, w_start, width))

    return views

def gaussian_mask(size=256, sigma=64, device='cpu'):
    """Create a 2D Gaussian mask for smooth blending."""
    x = torch.arange(size, device=device) - size // 2
    y = torch.arange(size, device=device) - size // 2
    x, y = torch.meshgrid(x, y, indexing='ij')
    d = torch.sqrt(x*x + y*y)
    mask = torch.exp(-d**2 / (2 * sigma**2))
    return mask / mask.max()

@torch.no_grad()
def generate_tiled(
    model, 
    height=1024, 
    width=1024, 
    steps=25, 
    cfg_scale=1.0, 
    class_label=0, 
    seed=None,
    device='cuda'
):
    if seed is not None:
        torch.manual_seed(seed)
        
    # Setup grid
    window_size = 256
    stride = 128
    views = get_views(height, width, window_size, stride)
    mask = gaussian_mask(window_size, sigma=64, device=device)
    
    # Initialize large noise
    x1 = torch.randn(1, 3, height, width, device=device)
    xt = x1.clone()
    
    # Time steps (1.0 -> 0.0)
    dt = 1.0 / steps
    timesteps = torch.linspace(1.0, 0.0, steps + 1, device=device)[:-1]
    
    print(f"Generating {height}x{width} texture with {len(views)} tiles per step...")
    
    for t in tqdm(timesteps, desc="Sampling"):
        t_batch = torch.full((1,), t, device=device)
        
        # Buffers for accumulation
        v_accum = torch.zeros_like(xt)
        weight_accum = torch.zeros_like(xt)
        
        # Process each tile
        for h_s, h_e, w_s, w_e in views:
            # Extract crop
            x_crop = xt[:, :, h_s:h_e, w_s:w_e]
            
            # Predict velocity for crop
            # Note: We might need to handle CFG here if we want it
            # For now, simple unconditional/conditional
            y = torch.tensor([class_label], device=device)
            v_crop = model(x_crop, t_batch, y)
            
            # Accumulate
            v_accum[:, :, h_s:h_e, w_s:w_e] += v_crop * mask
            weight_accum[:, :, h_s:h_e, w_s:w_e] += mask
            
        # Average velocity
        # Avoid division by zero (shouldn't happen with proper stride)
        v_pred = v_accum / (weight_accum + 1e-8)
        
        # Euler step
        xt = xt - v_pred * dt
        
    return (xt + 1) / 2

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--size", type=int, default=1024, help="Output size (square)")
    parser.add_argument("--steps", type=int, default=25, help="Sampling steps")
    parser.add_argument("--class_idx", type=int, default=9, help="Class index (default: crystalline)")
    parser.add_argument("--output", type=str, default="tiled_output.png")
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    # We need to know the config to init the model. 
    # Ideally we load it from the checkpoint, but for now we'll hardcode the known config
    # or try to load it safely.
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint.get('config', {
        'img_size': 256,
        'patch_size': 8,
        'in_channels': 3,
        'hidden_size': 512,
        'depth': 12,
        'num_heads': 8,
        'mlp_ratio': 4.0,
        'num_classes': 47
    })
    
    model = DiT_Texture_RoPE(
        img_size=config['img_size'],
        patch_size=config['patch_size'],
        in_channels=config['in_channels'],
        hidden_size=config['hidden_size'],
        depth=config['depth'],
        num_heads=config['num_heads'],
        mlp_ratio=config['mlp_ratio'],
        num_classes=config['num_classes']
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Generate
    img = generate_tiled(
        model, 
        height=args.size, 
        width=args.size, 
        steps=args.steps, 
        class_label=args.class_idx,
        device=device
    )
    
    save_image(img, args.output)
    print(f"Saved to {args.output}")

if __name__ == "__main__":
    main()
