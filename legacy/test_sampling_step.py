"""
Test a single denoising step to see if the math is correct
"""
import torch
from dit_texture import DiT_Texture, GaussianDiffusion
from torchvision import transforms
from PIL import Image
import os

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load model
model = DiT_Texture(
    img_size=64, patch_size=8, in_channels=3,
    hidden_size=192, depth=6, num_heads=3,
    mlp_ratio=4.0, num_classes=4
).to(device)

checkpoint = torch.load('overfit_checkpoint.pt')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Load image
transform = transforms.Compose([
    transforms.Resize(64),
    transforms.CenterCrop(64),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

img_path = os.path.join('dtd', 'images', 'banded', os.listdir('dtd/images/banded')[0])
img = Image.open(img_path).convert('RGB')
img_tensor = transform(img).unsqueeze(0).to(device)

# Setup diffusion
diffusion = GaussianDiffusion(timesteps=1000, beta_schedule='cosine')
diffusion.betas = diffusion.betas.to(device)
diffusion.alphas = diffusion.alphas.to(device)
diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)
diffusion.alphas_cumprod_prev = diffusion.alphas_cumprod_prev.to(device)
diffusion.sqrt_alphas_cumprod = diffusion.sqrt_alphas_cumprod.to(device)
diffusion.sqrt_one_minus_alphas_cumprod = diffusion.sqrt_one_minus_alphas_cumprod.to(device)
diffusion.posterior_variance = diffusion.posterior_variance.to(device)

print("Testing denoising step t=100 -> t=99")

# Start at t=100
t_start = 100
t = torch.tensor([t_start], device=device).long()

# Add noise to get x_t
noise = torch.randn_like(img_tensor)
x_t = diffusion.q_sample(img_tensor, t, noise=noise)

print(f"\nGround truth x_0 stats:")
print(f"  Mean: {img_tensor.mean():.3f}, Std: {img_tensor.std():.3f}")

print(f"\nNoisy x_{t_start} stats:")
print(f"  Mean: {x_t.mean():.3f}, Std: {x_t.std():.3f}")

# Predict noise using model
with torch.no_grad():
    predicted_noise = model(x_t, t, torch.tensor([0], device=device))

print(f"\nPredicted noise stats:")
print(f"  Mean: {predicted_noise.mean():.3f}, Std: {predicted_noise.std():.3f}")
print(f"True noise stats:")
print(f"  Mean: {noise.mean():.3f}, Std: {noise.std():.3f}")
print(f"Noise MSE: {torch.nn.functional.mse_loss(predicted_noise, noise).item():.6f}")

# Manual denoising step (DDPM formula)
# p(x_{t-1} | x_t) mean:
# mean = 1/sqrt(alpha_t) * (x_t - beta_t/sqrt(1-alpha_bar_t) * eps)

alpha_t = diffusion.alphas[t_start]
beta_t = diffusion.betas[t_start]
alpha_bar_t = diffusion.alphas_cumprod[t_start]
sqrt_alpha_t = torch.sqrt(alpha_t)
sqrt_one_minus_alpha_bar_t = diffusion.sqrt_one_minus_alphas_cumprod[t_start]

print(f"\nDiffusion params at t={t_start}:")
print(f"  alpha_t: {alpha_t:.6f}")
print(f"  beta_t: {beta_t:.6f}")
print(f"  alpha_bar_t: {alpha_bar_t:.6f}")
print(f"  sqrt(1-alpha_bar_t): {sqrt_one_minus_alpha_bar_t:.6f}")

# Manual calculation
manual_mean = (1.0 / sqrt_alpha_t) * (x_t - (beta_t / sqrt_one_minus_alpha_bar_t) * predicted_noise)

print(f"\nManual denoising mean stats:")
print(f"  Mean: {manual_mean.mean():.3f}, Std: {manual_mean.std():.3f}")

# Using p_sample function
x_t_minus_1 = diffusion.p_sample(model, x_t, t, t_start, torch.tensor([0], device=device))

print(f"\np_sample output stats:")
print(f"  Mean: {x_t_minus_1.mean():.3f}, Std: {x_t_minus_1.std():.3f}")

# The expected x_{t-1} from true forward process
t_prev = torch.tensor([t_start - 1], device=device).long()
x_t_minus_1_true = diffusion.q_sample(img_tensor, t_prev, noise=noise)

print(f"\nTrue x_{t_start-1} stats:")
print(f"  Mean: {x_t_minus_1_true.mean():.3f}, Std: {x_t_minus_1_true.std():.3f}")

print(f"\nMSE between denoised and true x_{t_start-1}: {torch.nn.functional.mse_loss(x_t_minus_1, x_t_minus_1_true).item():.6f}")
