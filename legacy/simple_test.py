"""
Simplest possible test - can the model output zeros?
"""
import torch
from dit_texture import DiT_Texture

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Create model
model = DiT_Texture(
    img_size=64,
    patch_size=8,
    in_channels=3,
    hidden_size=192,
    depth=6,
    num_heads=3,
    mlp_ratio=4.0,
    num_classes=4
).to(device)

print("Testing if model starts with zero output (as it should)...")

# Create dummy input
x = torch.randn(1, 3, 64, 64, device=device)
t = torch.tensor([500], device=device, dtype=torch.long)
y = torch.tensor([0], device=device, dtype=torch.long)

# Forward pass
model.eval()
with torch.no_grad():
    output = model(x, t, y)

print(f"\nModel output stats (should be all zeros or very close):")
print(f"  Min: {output.min().item():.6f}")
print(f"  Max: {output.max().item():.6f}")
print(f"  Mean: {output.mean().item():.6f}")
print(f"  Std: {output.std().item():.6f}")
print(f"  Abs mean: {output.abs().mean().item():.6f}")

if output.abs().mean().item() < 1e-6:
    print("\n✓ Model correctly outputs zeros initially!")
else:
    print(f"\n✗ Model is NOT outputting zeros! Something is wrong.")
    print(f"   Expected abs mean < 1e-6, got {output.abs().mean().item():.6f}")
