"""
Test native infinite scaling with Windowed Attention.
Generates a 1024x1024 texture using the 256x256 trained model.
"""

import torch
from torchvision.utils import save_image
import argparse
import os

from dit_texture_rope import DiT_Texture_RoPE
from flow_matching import RectifiedFlow

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints_windowed_fast", help="Checkpoint directory")
    parser.add_argument("--size", type=int, default=1024, help="Output size (must be divisible by patch_size)")
    parser.add_argument("--class_idx", type=int, default=9, help="Class index (default: crystalline)")
    parser.add_argument("--steps", type=int, default=25, help="Sampling steps")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Find latest checkpoint
    checkpoint_files = [f for f in os.listdir(args.checkpoint_dir) if f.startswith('dit_fast_step_')]
    if not checkpoint_files:
        print("No checkpoints found!")
        return
    
    checkpoint_files = sorted(checkpoint_files, key=lambda x: int(x.split('_')[-1].replace('.pt', '')))
    latest_checkpoint = os.path.join(args.checkpoint_dir, checkpoint_files[-1])
    print(f"Loading checkpoint: {latest_checkpoint}")

    # Load Checkpoint
    checkpoint = torch.load(latest_checkpoint, map_location=device)
    config = checkpoint.get('config', {
        'img_size': 256,
        'patch_size': 8,
        'in_channels': 3,
        'hidden_size': 512,
        'depth': 12,
        'num_heads': 8,
        'mlp_ratio': 4.0,
        'num_classes': 47,
        'window_size': 8
    })

    # Initialize Model
    model = DiT_Texture_RoPE(
        img_size=config['img_size'],
        patch_size=config['patch_size'],
        in_channels=config['in_channels'],
        hidden_size=config['hidden_size'],
        depth=config['depth'],
        num_heads=config['num_heads'],
        mlp_ratio=config['mlp_ratio'],
        num_classes=config['num_classes'],
        window_size=config['window_size']
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Flow Matching Sampler
    flow = RectifiedFlow()

    print(f"Generating {args.size}x{args.size} texture...")
    
    with torch.no_grad():
        # Start from random noise at target resolution
        x1 = torch.randn(1, 3, args.size, args.size, device=device)
        y = torch.tensor([args.class_idx], device=device)
        
        # Sample
        # Note: The model will automatically handle the larger size by creating more windows!
        samples = flow.sample_euler(model, x1, steps=args.steps, class_labels=y)
        
        # Save
        samples = (samples + 1) / 2
        save_path = f"test_scaling_{args.size}.png"
        save_image(samples, save_path)
        print(f"Saved to {save_path}")

if __name__ == "__main__":
    main()
