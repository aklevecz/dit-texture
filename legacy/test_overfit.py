"""
Quick overfitting test - train on just a few images to verify the implementation works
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
        print("ERROR: No images found! Make sure DTD dataset is in ./dtd/images/")
        return

    # Stack into batch
    train_images = torch.stack(images).to(device)
    train_labels = torch.tensor(labels, device=device)

    print(f"\nTraining on {len(images)} images to overfit")
    print(f"Image shape: {train_images.shape}")

    # Create small model
    model = DiT_Texture(
        img_size=64,
        patch_size=8,
        in_channels=3,
        hidden_size=192,  # Smaller
        depth=6,           # Fewer layers
        num_heads=3,
        mlp_ratio=4.0,
        num_classes=4
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f'Model parameters: {num_params:,}')

    # Training setup - lower LR for better convergence
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    diffusion = GaussianDiffusion(timesteps=1000, beta_schedule='cosine')

    # Move diffusion parameters to device
    diffusion.betas = diffusion.betas.to(device)
    diffusion.alphas = diffusion.alphas.to(device)
    diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)
    diffusion.alphas_cumprod_prev = diffusion.alphas_cumprod_prev.to(device)
    diffusion.sqrt_alphas_cumprod = diffusion.sqrt_alphas_cumprod.to(device)
    diffusion.sqrt_one_minus_alphas_cumprod = diffusion.sqrt_one_minus_alphas_cumprod.to(device)
    diffusion.posterior_variance = diffusion.posterior_variance.to(device)

    # Check for existing checkpoint
    checkpoint_path = 'overfit_checkpoint.pt'
    start_epoch = 1

    if os.path.exists(checkpoint_path):
        print(f"\nFound checkpoint at {checkpoint_path}, loading...")
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        print(f"Resuming from epoch {start_epoch}, previous loss: {checkpoint['loss']:.6f}")

    # Train to overfit on these few images
    print("\nStarting overfitting test (should see loss go to ~0)...")
    print("Checkpoint will be saved every 50 epochs")
    for epoch in range(start_epoch, 10001):  # Increased to 10000 epochs
        model.train()

        # Train on the same few images repeatedly
        batch_size = len(images)

        # Sample random timesteps
        t = torch.randint(0, diffusion.timesteps, (batch_size,), device=device).long()

        # Sample noise
        noise = torch.randn_like(train_images)

        # Add noise to images
        x_noisy = diffusion.q_sample(train_images, t, noise=noise)

        # Predict noise
        predicted_noise = model(x_noisy, t, train_labels)

        # Calculate loss
        loss = F.mse_loss(predicted_noise, noise)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            print(f'Epoch {epoch}, Loss: {loss.item():.6f}')

        # Save checkpoint every 50 epochs
        if epoch % 50 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss.item(),
            }, checkpoint_path)

        # Generate samples every 50 epochs
        if epoch % 50 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                # Generate samples from each class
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

                # Also save the original training images for comparison
                originals = (train_images + 1) / 2

                # Combine originals and generated
                comparison = torch.cat([originals, samples], dim=0)
                save_image(comparison, f'overfit_test_epoch_{epoch}.png', nrow=len(images))
                print(f"Saved samples to overfit_test_epoch_{epoch}.png (top row: originals, bottom row: generated)")

        # If loss is very low, we've successfully overfit
        if loss.item() < 0.001:
            print(f"\nSuccessfully overfit! Loss: {loss.item():.6f}")
            print("The implementation works - model can memorize the training data.")
            # Save final checkpoint
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss.item(),
            }, checkpoint_path)
            break

    print("\nOverfitting test complete!")
    if loss.item() > 0.01:
        print(f"Warning: Loss is still high ({loss.item():.6f}). May need more epochs or there's an issue.")
        print(f"Checkpoint saved to {checkpoint_path} - run again to continue training.")
    else:
        print(f"Final loss: {loss.item():.6f} - Implementation appears correct!")


if __name__ == '__main__':
    main()
