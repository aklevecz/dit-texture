"""
Test with DDIM sampling instead of DDPM - deterministic, fewer steps
"""
import torch
from dit_texture import DiT_Texture, GaussianDiffusion
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
import os
from tqdm import tqdm

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load trained model
model = DiT_Texture(
    img_size=64, patch_size=8, in_channels=3,
    hidden_size=192, depth=6, num_heads=3,
    mlp_ratio=4.0, num_classes=4
).to(device)

checkpoint = torch.load('overfit_checkpoint.pt')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"Loaded model from epoch {checkpoint['epoch']}")

# Load the training images
transform = transforms.Compose([
    transforms.Resize(64),
    transforms.CenterCrop(64),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

images = []
categories = ['banded', 'blotchy', 'braided', 'bubbly']
for idx, cat in enumerate(categories):
    img_dir = os.path.join('dtd', 'images', cat)
    if os.path.exists(img_dir):
        img_files = [f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))]
        if img_files:
            img_path = os.path.join(img_dir, img_files[0])
            img = Image.open(img_path).convert('RGB')
            img_tensor = transform(img)
            images.append(img_tensor)

train_images = torch.stack(images).to(device)

# Setup diffusion
diffusion = GaussianDiffusion(timesteps=1000, beta_schedule='cosine')
diffusion.betas = diffusion.betas.to(device)
diffusion.alphas = diffusion.alphas.to(device)
diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)
diffusion.sqrt_alphas_cumprod = diffusion.sqrt_alphas_cumprod.to(device)
diffusion.sqrt_one_minus_alphas_cumprod = diffusion.sqrt_one_minus_alphas_cumprod.to(device)

@torch.no_grad()
def ddim_sample(model, diffusion, image_size, batch_size, channels, class_labels, device, ddim_steps=50):
    """
    DDIM sampling - deterministic, uses fewer steps
    """
    # Create timestep schedule (e.g., 50 steps instead of 1000)
    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    print(f"DDIM with {len(timesteps)} steps: {timesteps[:10]}... (showing first 10)")

    img = torch.randn((batch_size, channels, image_size, image_size), device=device)

    for i, t in enumerate(tqdm(timesteps, desc='DDIM Sampling')):
        t_tensor = torch.full((batch_size,), t, device=device, dtype=torch.long)

        # Predict noise
        predicted_noise = model(img, t_tensor, class_labels)

        # DDIM update rule (deterministic)
        alpha_t = diffusion.alphas_cumprod[t]

        if i < len(timesteps) - 1:
            alpha_t_prev = diffusion.alphas_cumprod[timesteps[i + 1]]
        else:
            alpha_t_prev = torch.tensor(1.0, device=device)

        # Predict x0
        pred_x0 = (img - torch.sqrt(1 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)

        # Clip for stability
        pred_x0 = torch.clamp(pred_x0, -1, 1)

        # Direction pointing to x_t
        dir_xt = torch.sqrt(1 - alpha_t_prev) * predicted_noise

        # Update
        img = torch.sqrt(alpha_t_prev) * pred_x0 + dir_xt

    return img

print("\nGenerating samples with DDIM (50 steps)...")

sample_classes = torch.arange(0, len(images), device=device)
samples = ddim_sample(
    model, diffusion,
    image_size=64,
    batch_size=len(images),
    channels=3,
    class_labels=sample_classes,
    device=device,
    ddim_steps=50
)

samples = (samples + 1) / 2
originals = (train_images + 1) / 2
comparison = torch.cat([originals, samples], dim=0)
save_image(comparison, f'ddim_samples.png', nrow=len(images))
print(f"\nSaved ddim_samples.png")

print("\nTrying with MORE steps (100)...")
samples = ddim_sample(
    model, diffusion,
    image_size=64,
    batch_size=len(images),
    channels=3,
    class_labels=sample_classes,
    device=device,
    ddim_steps=100
)

samples = (samples + 1) / 2
comparison = torch.cat([originals, samples], dim=0)
save_image(comparison, f'ddim_samples_100steps.png', nrow=len(images))
print(f"Saved ddim_samples_100steps.png")
