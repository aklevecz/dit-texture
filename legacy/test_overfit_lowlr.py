"""
Quick overfitting test with LOWER learning rate - fresh start
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
import os
from tqdm import tqdm

# Import from main file
from dit_texture import DiT_Texture, GaussianDiffusion

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Load just 4 images from the dataset
    transform = transforms.Compose([
        transforms.Resize(64),
        transforms.CenterCrop(64),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    # Manually load 4 images
    images = []
    labels = []

    # Try to find first available category with images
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
                print(f"Loaded: {cat} - {img_files[0]}")

    if len(images) == 0:
        print("ERROR: No images found!")
        return

    # Stack into batch
    train_images = torch.stack(images).to(device)
    train_labels = torch.tensor(labels, device=device)

    print(f"\nTraining on {len(images)} images with LOWER LR (2e-5)")
    print(f"Image shape: {train_images.shape}")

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

    num_params = sum(p.numel() for p in model.parameters())
    print(f'Model parameters: {num_params:,}')

    # LOWER learning rate
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    diffusion = GaussianDiffusion(timesteps=1000, beta_schedule='cosine')

    # Move diffusion parameters to device
    diffusion.betas = diffusion.betas.to(device)
    diffusion.alphas = diffusion.alphas.to(device)
    diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)
    diffusion.alphas_cumprod_prev = diffusion.alphas_cumprod_prev.to(device)
    diffusion.sqrt_alphas_cumprod = diffusion.sqrt_alphas_cumprod.to(device)
    diffusion.sqrt_one_minus_alphas_cumprod = diffusion.sqrt_one_minus_alphas_cumprod.to(device)
    diffusion.posterior_variance = diffusion.posterior_variance.to(device)

    # Train
    print("\nTraining...")
    for epoch in range(1, 20001):
        model.train()

        batch_size = len(images)
        t = torch.randint(0, diffusion.timesteps, (batch_size,), device=device).long()
        noise = torch.randn_like(train_images)
        x_noisy = diffusion.q_sample(train_images, t, noise=noise)
        predicted_noise = model(x_noisy, t, train_labels)
        loss = F.mse_loss(predicted_noise, noise)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 100 == 0:
            print(f'Epoch {epoch}, Loss: {loss.item():.6f}')

        # Generate samples
        if epoch % 1000 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                sample_classes = torch.arange(0, len(images), device=device)
                samples, _ = diffusion.sample(
                    model,
                    image_size=64,
                    batch_size=len(images),
                    channels=3,
                    class_labels=sample_classes,
                    device=device
                )
                samples = (samples + 1) / 2
                originals = (train_images + 1) / 2
                comparison = torch.cat([originals, samples], dim=0)
                save_image(comparison, f'lowlr_test_epoch_{epoch}.png', nrow=len(images))
                print(f"Saved lowlr_test_epoch_{epoch}.png")

        if loss.item() < 0.001:
            print(f"\nSuccess! Loss: {loss.item():.6f}")
            break

    print(f"\nFinal loss: {loss.item():.6f}")


if __name__ == '__main__':
    main()
