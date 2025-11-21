"""
Analyze loss across different timesteps to see if model is learning uniformly
"""
import torch
from dit_texture import DiT_Texture, GaussianDiffusion
from torchvision import transforms
from PIL import Image
import os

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

# Load the 4 training images
transform = transforms.Compose([
    transforms.Resize(64),
    transforms.CenterCrop(64),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

images = []
labels = []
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
            labels.append(idx)

train_images = torch.stack(images).to(device)
train_labels = torch.tensor(labels, device=device)

# Setup diffusion
diffusion = GaussianDiffusion(timesteps=1000, beta_schedule='cosine')
diffusion.betas = diffusion.betas.to(device)
diffusion.alphas = diffusion.alphas.to(device)
diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)
diffusion.sqrt_alphas_cumprod = diffusion.sqrt_alphas_cumprod.to(device)
diffusion.sqrt_one_minus_alphas_cumprod = diffusion.sqrt_one_minus_alphas_cumprod.to(device)

print("\nLoss breakdown by timestep range:")
print("=" * 50)

timestep_ranges = [
    (0, 100, "Early (0-100)"),
    (100, 300, "Early-Mid (100-300)"),
    (300, 600, "Mid (300-600)"),
    (600, 900, "Mid-Late (600-900)"),
    (900, 1000, "Late (900-1000)")
]

with torch.no_grad():
    for t_start, t_end, label in timestep_ranges:
        losses = []

        # Test 50 timesteps in this range
        for _ in range(50):
            t_val = torch.randint(t_start, t_end, (len(images),), device=device).long()
            noise = torch.randn_like(train_images)
            x_noisy = diffusion.q_sample(train_images, t_val, noise=noise)
            predicted_noise = model(x_noisy, t_val, train_labels)
            loss = torch.nn.functional.mse_loss(predicted_noise, noise)
            losses.append(loss.item())

        avg_loss = sum(losses) / len(losses)
        print(f"{label:20s}: {avg_loss:.6f}")

print("\nIf early timesteps have low loss but late ones are high,")
print("the model is learning but struggling with high noise levels.")
