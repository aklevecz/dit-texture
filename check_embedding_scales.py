"""
Check if timestep embeddings have proper scale
"""
import torch
from dit_texture import DiT_Texture

device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = DiT_Texture(
    img_size=64, patch_size=8, in_channels=3,
    hidden_size=128, depth=4, num_heads=4,
    mlp_ratio=4.0, num_classes=1
).to(device)

checkpoint = torch.load('prove_it_checkpoint.pt')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print("Checking embedding scales...\n")

x = torch.randn(1, 3, 64, 64, device=device)
t_low = torch.tensor([10], device=device)
t_high = torch.tensor([990], device=device)
y = torch.tensor([0], device=device)

# Get embeddings
with torch.no_grad():
    t_emb_low = model.t_embedder(t_low)
    t_emb_high = model.t_embedder(t_high)
    y_emb = model.y_embedder(y)
    x_emb = model.x_embedder(x)

print(f"Timestep embedding t=10:")
print(f"  Mean: {t_emb_low.mean():.4f}, Std: {t_emb_low.std():.4f}")
print(f"  Norm: {t_emb_low.norm():.4f}")

print(f"\nTimestep embedding t=990:")
print(f"  Mean: {t_emb_high.mean():.4f}, Std: {t_emb_high.std():.4f}")
print(f"  Norm: {t_emb_high.norm():.4f}")

print(f"\nDifference between t=10 and t=990:")
diff = (t_emb_low - t_emb_high).abs().mean()
print(f"  Mean abs diff: {diff:.4f}")

print(f"\nLabel embedding:")
print(f"  Mean: {y_emb.mean():.4f}, Std: {y_emb.std():.4f}")
print(f"  Norm: {y_emb.norm():.4f}")

print(f"\nSpatial patch embeddings (x_embedder output):")
print(f"  Shape: {x_emb.shape}")
print(f"  Mean: {x_emb.mean():.4f}, Std: {x_emb.std():.4f}")
print(f"  Mean norm per patch: {x_emb.norm(dim=-1).mean():.4f}")

print(f"\n" + "="*60)
if diff < 0.1:
    print("WARNING: Timestep embeddings might be too similar!")
    print("The model may not be learning timestep-conditional behavior properly.")
else:
    print("Timestep embeddings look okay")
print("="*60)
