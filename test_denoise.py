"""
Test if we can denoise a real image back to itself
"""
import torch
from dit_texture import DiT_Texture, GaussianDiffusion
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
import os

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")

# Load the trained model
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

# Load checkpoint
checkpoint = torch.load('overfit_checkpoint.pt')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"Loaded model from epoch {checkpoint['epoch']}, loss: {checkpoint['loss']:.6f}")

# Load the training image
transform = transforms.Compose([
    transforms.Resize(64),
    transforms.CenterCrop(64),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

img_path = os.path.join('dtd', 'images', 'banded', os.listdir('dtd/images/banded')[0])
img = Image.open(img_path).convert('RGB')
img_tensor = transform(img).unsqueeze(0).to(device)

print(f"\nOriginal image shape: {img_tensor.shape}")

# Create diffusion
diffusion = GaussianDiffusion(timesteps=1000, beta_schedule='cosine')
diffusion.betas = diffusion.betas.to(device)
diffusion.alphas = diffusion.alphas.to(device)
diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)
diffusion.alphas_cumprod_prev = diffusion.alphas_cumprod_prev.to(device)
diffusion.sqrt_alphas_cumprod = diffusion.sqrt_alphas_cumprod.to(device)
diffusion.sqrt_one_minus_alphas_cumprod = diffusion.sqrt_one_minus_alphas_cumprod.to(device)
diffusion.posterior_variance = diffusion.posterior_variance.to(device)

# Test: add noise at timestep 100, then try to predict the noise
print("\nTest: Can we predict noise correctly?")
test_timesteps = [100, 500, 900]

for t_val in test_timesteps:
    t = torch.tensor([t_val], device=device).long()
    noise = torch.randn_like(img_tensor)

    # Add noise
    x_noisy = diffusion.q_sample(img_tensor, t, noise=noise)

    # Predict noise
    with torch.no_grad():
        predicted_noise = model(x_noisy, t, torch.tensor([0], device=device))

    # Calculate error
    noise_error = torch.nn.functional.mse_loss(predicted_noise, noise)
    print(f"  t={t_val}: noise prediction MSE = {noise_error.item():.6f}")

    # Try to reconstruct original
    # x_0 = (x_t - sqrt(1-alpha_bar_t) * predicted_noise) / sqrt(alpha_bar_t)
    sqrt_alpha_bar = diffusion.sqrt_alphas_cumprod[t_val]
    sqrt_one_minus_alpha_bar = diffusion.sqrt_one_minus_alphas_cumprod[t_val]

    x0_pred = (x_noisy - sqrt_one_minus_alpha_bar * predicted_noise) / sqrt_alpha_bar
    reconstruction_error = torch.nn.functional.mse_loss(x0_pred, img_tensor)
    print(f"           reconstruction MSE = {reconstruction_error.item():.6f}")

print("\nIf noise prediction MSE is low (<0.1) but samples are still bad,")
print("then the problem is in the sampling loop (p_sample function).")
