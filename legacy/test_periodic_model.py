"""
Test script to verify the periodic RoPE model works correctly
"""

import torch
from dit_texture_periodic_rope import DiT_Texture_Periodic_RoPE

def test_model():
    print("Testing DiT with Periodic RoPE...")
    print("="*60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Create model
    model = DiT_Texture_Periodic_RoPE(
        img_size=256,
        patch_size=8,
        in_channels=3,
        hidden_size=512,
        depth=12,
        num_heads=8,
        mlp_ratio=4.0,
        num_classes=47,
        window_size=16
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print()

    # Test at multiple resolutions
    resolutions = [128, 256, 512]
    batch_size = 2

    for res in resolutions:
        print(f"Testing at {res}x{res}...")

        # Create dummy inputs
        x = torch.randn(batch_size, 3, res, res, device=device)
        t = torch.randint(0, 1000, (batch_size,), device=device)
        y = torch.randint(0, 47, (batch_size,), device=device)

        # Forward pass
        try:
            with torch.no_grad():
                output = model(x, t, y)

            # Check output shape
            expected_shape = (batch_size, 3, res, res)
            assert output.shape == expected_shape, f"Expected {expected_shape}, got {output.shape}"

            print(f"  [OK] Output shape: {output.shape}")
            print(f"  [OK] Output range: [{output.min():.3f}, {output.max():.3f}]")

        except Exception as e:
            print(f"  [ERROR] Error: {e}")
            raise

    print()
    print("="*60)
    print("All tests passed!")
    print()
    print("Key Features:")
    print("  - Periodic RoPE: Toroidal topology for seamless tiling")
    print("  - Windowed Attention: 16x16 local windows with wraparound")
    print("  - Variable Resolution: Works at 128, 256, 512, and beyond!")
    print()
    print("Ready to train with:")
    print("  python train_periodic_rope.py")


if __name__ == '__main__':
    test_model()
