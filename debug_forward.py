"""
Debug the forward pass to see what's happening
"""
import torch
from dit_texture import DiT_Texture, GaussianDiffusion
from torchvision import transforms
from PIL import Image
import os

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")

# Create tiny model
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

# Load one image
transform = transforms.Compose([
    transforms.Resize(64),
    transforms.CenterCrop(64),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

img_path = os.path.join('dtd', 'images', 'banded', os.listdir('dtd/images/banded')[0])
img = Image.open(img_path).convert('RGB')
img_tensor = transform(img).unsqueeze(0).to(device)

print(f"\nImage tensor stats:")
print(f"  Shape: {img_tensor.shape}")
print(f"  Min: {img_tensor.min().item():.3f}")
print(f"  Max: {img_tensor.max().item():.3f}")
print(f"  Mean: {img_tensor.mean().item():.3f}")
print(f"  Std: {img_tensor.std().item():.3f}")

# Create diffusion
diffusion = GaussianDiffusion(timesteps=1000, beta_schedule='cosine')
diffusion.betas = diffusion.betas.to(device)
diffusion.alphas = diffusion.alphas.to(device)
diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)
diffusion.sqrt_alphas_cumprod = diffusion.sqrt_alphas_cumprod.to(device)
diffusion.sqrt_one_minus_alphas_cumprod = diffusion.sqrt_one_minus_alphas_cumprod.to(device)

# Test at different timesteps
timesteps_to_test = [0, 100, 500, 999]

print("\n" + "="*60)
print("Testing diffusion process at different timesteps:")
print("="*60)

for t_val in timesteps_to_test:
    t = torch.tensor([t_val], device=device).long()
    noise = torch.randn_like(img_tensor)

    # Add noise
    x_noisy = diffusion.q_sample(img_tensor, t, noise=noise)

    print(f"\nTimestep t={t_val}:")
    print(f"  sqrt_alpha_cumprod: {diffusion.sqrt_alphas_cumprod[t_val].item():.4f}")
    print(f"  sqrt_1-alpha_cumprod: {diffusion.sqrt_one_minus_alphas_cumprod[t_val].item():.4f}")
    print(f"  Noisy image stats:")
    print(f"    Min: {x_noisy.min().item():.3f}")
    print(f"    Max: {x_noisy.max().item():.3f}")
    print(f"    Mean: {x_noisy.mean().item():.3f}")
    print(f"    Std: {x_noisy.std().item():.3f}")

    # Predict noise
    model.eval()
    with torch.no_grad():
        predicted_noise = model(x_noisy, t, torch.tensor([0], device=device))

    print(f"  Predicted noise stats:")
    print(f"    Min: {predicted_noise.min().item():.3f}")
    print(f"    Max: {predicted_noise.max().item():.3f}")
    print(f"    Mean: {predicted_noise.mean().item():.3f}")
    print(f"    Std: {predicted_noise.std().item():.3f}")

    print(f"  True noise stats:")
    print(f"    Min: {noise.min().item():.3f}")
    print(f"    Max: {noise.max().item():.3f}")
    print(f"    Mean: {noise.mean().item():.3f}")
    print(f"    Std: {noise.std().item():.3f}")

    loss = torch.nn.functional.mse_loss(predicted_noise, noise)
    print(f"  Loss: {loss.item():.4f}")

print("\n" + "="*60)
print("Checking model gradients flow:")
print("="*60)

model.train()
t = torch.tensor([500], device=device).long()
noise = torch.randn_like(img_tensor)
x_noisy = diffusion.q_sample(img_tensor, t, noise=noise)

predicted_noise = model(x_noisy, t, torch.tensor([0], device=device))
loss = torch.nn.functional.mse_loss(predicted_noise, noise)

loss.backward()

# Check if gradients are flowing
has_grad = False
grad_norms = []
for name, param in model.named_parameters():
    if param.grad is not None:
        grad_norm = param.grad.norm().item()
        grad_norms.append(grad_norm)
        has_grad = True
        if grad_norm > 1e-6:
            print(f"  {name}: grad_norm = {grad_norm:.6f}")

if has_grad:
    print(f"\n✓ Gradients are flowing")
    print(f"  Mean grad norm: {sum(grad_norms)/len(grad_norms):.6f}")
    print(f"  Max grad norm: {max(grad_norms):.6f}")
else:
    print(f"\n✗ No gradients!")
