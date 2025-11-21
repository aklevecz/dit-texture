"""
AGGRESSIVE OVERFIT TEST - Prove the implementation works
- Train on just 1 image
- Focus heavily on early timesteps (t=0-300)
- Higher learning rate
- Train until perfect reconstruction
- Use DDIM sampling for testing (cleaner)
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
import os
from tqdm import tqdm

from dit_texture import DiT_Texture, GaussianDiffusion

def ddim_sample(model, diffusion, image_size, batch_size, channels, class_labels, device, ddim_steps=100):
    """DDIM sampling - deterministic"""
    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    img = torch.randn((batch_size, channels, image_size, image_size), device=device)

    for i in tqdm(timesteps, desc='DDIM'):
        t_tensor = torch.full((batch_size,), i, device=device, dtype=torch.long)
        predicted_noise = model(img, t_tensor, class_labels)

        alpha_t = diffusion.alphas_cumprod[i]
        alpha_t_prev = diffusion.alphas_cumprod[timesteps[timesteps.index(i) + 1]] if i != timesteps[-1] else torch.tensor(1.0, device=device)

        pred_x0 = (img - torch.sqrt(1 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)
        pred_x0 = torch.clamp(pred_x0, -1, 1)

        dir_xt = torch.sqrt(1 - alpha_t_prev) * predicted_noise
        img = torch.sqrt(alpha_t_prev) * pred_x0 + dir_xt

    return img

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    print("\n" + "="*60)
    print("AGGRESSIVE OVERFIT TEST")
    print("="*60)
    print("Goal: Train on 1 image until perfect reconstruction")
    print("Strategy:")
    print("  - 80% training on early timesteps (t=0-300)")
    print("  - 20% training on all timesteps")
    print("  - Higher LR: 2e-4")
    print("  - Use DDIM for sampling (deterministic)")
    print("="*60)

    # Load just 1 image
    transform = transforms.Compose([
        transforms.Resize(64),
        transforms.CenterCrop(64),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    img_path = os.path.join('dtd', 'images', 'banded', os.listdir('dtd/images/banded')[0])
    img = Image.open(img_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)
    label = torch.tensor([0], device=device)

    print(f"\nLoaded 1 image: {img_path}")
    print(f"Image shape: {img_tensor.shape}")

    # Smaller model for faster training
    model = DiT_Texture(
        img_size=64,
        patch_size=8,
        in_channels=3,
        hidden_size=128,  # Even smaller
        depth=4,          # Fewer layers
        num_heads=4,
        mlp_ratio=4.0,
        num_classes=1
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f'Model parameters: {num_params:,}')

    # Higher LR for faster convergence
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    diffusion = GaussianDiffusion(timesteps=1000, beta_schedule='cosine')

    # Move to device
    diffusion.betas = diffusion.betas.to(device)
    diffusion.alphas = diffusion.alphas.to(device)
    diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)
    diffusion.alphas_cumprod_prev = diffusion.alphas_cumprod_prev.to(device)
    diffusion.sqrt_alphas_cumprod = diffusion.sqrt_alphas_cumprod.to(device)
    diffusion.sqrt_one_minus_alphas_cumprod = diffusion.sqrt_one_minus_alphas_cumprod.to(device)
    diffusion.posterior_variance = diffusion.posterior_variance.to(device)

    # Checkpoint
    checkpoint_path = 'prove_it_checkpoint.pt'
    start_epoch = 1

    if os.path.exists(checkpoint_path):
        print(f"\nLoading checkpoint...")
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        print(f"Resuming from epoch {start_epoch}")

    print("\nStarting training...")
    print("Will train until early timestep loss < 0.01")

    for epoch in range(start_epoch, 100001):
        model.train()

        # WEIGHTED TIMESTEP SAMPLING - 80% early, 20% all
        if torch.rand(1).item() < 0.8:
            t = torch.randint(0, 300, (1,), device=device).long()  # Early timesteps
        else:
            t = torch.randint(0, diffusion.timesteps, (1,), device=device).long()

        noise = torch.randn_like(img_tensor)
        x_noisy = diffusion.q_sample(img_tensor, t, noise=noise)
        predicted_noise = model(x_noisy, t, label)
        loss = F.mse_loss(predicted_noise, noise)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # Gradient clipping
        optimizer.step()

        if epoch % 100 == 0:
            # Check early timestep loss
            model.eval()
            with torch.no_grad():
                early_losses = []
                for _ in range(50):
                    t_early = torch.randint(0, 200, (1,), device=device).long()
                    noise_test = torch.randn_like(img_tensor)
                    x_noisy_test = diffusion.q_sample(img_tensor, t_early, noise=noise_test)
                    pred_noise_test = model(x_noisy_test, t_early, label)
                    early_loss = F.mse_loss(pred_noise_test, noise_test)
                    early_losses.append(early_loss.item())
                avg_early_loss = sum(early_losses) / len(early_losses)

            print(f'Epoch {epoch:5d} | Current loss: {loss.item():.6f} | Avg early (t<200) loss: {avg_early_loss:.6f}')

        # Save checkpoint
        if epoch % 1000 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss.item(),
            }, checkpoint_path)

        # Generate samples with DDIM
        if epoch % 2000 == 0 or epoch == 100:
            model.eval()
            with torch.no_grad():
                samples = ddim_sample(model, diffusion, 64, 1, 3, label, device, ddim_steps=100)
                samples = (samples + 1) / 2
                original = (img_tensor + 1) / 2
                comparison = torch.cat([original, samples], dim=0)
                save_image(comparison, f'prove_it_epoch_{epoch}.png', nrow=1)
                print(f"  --> Saved prove_it_epoch_{epoch}.png")

        # Success condition
        if epoch % 100 == 0:
            if avg_early_loss < 0.01:
                print(f"\n{'='*60}")
                print(f"SUCCESS! Early timestep loss < 0.01")
                print(f"Epoch: {epoch}, Early loss: {avg_early_loss:.6f}")
                print(f"{'='*60}")

                # Final sample
                model.eval()
                with torch.no_grad():
                    samples = ddim_sample(model, diffusion, 64, 1, 3, label, device, ddim_steps=200)
                    samples = (samples + 1) / 2
                    original = (img_tensor + 1) / 2
                    comparison = torch.cat([original, samples], dim=0)
                    save_image(comparison, f'prove_it_FINAL.png', nrow=1)
                    print(f"Saved prove_it_FINAL.png")

                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': avg_early_loss,
                }, checkpoint_path)
                break

    print("\nTest complete!")

if __name__ == '__main__':
    main()
