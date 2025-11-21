"""
Test if the issue is with EMA sampling vs regular model sampling
"""
import torch
from torchvision.utils import save_image
from tqdm import tqdm

from dit_texture import DiT_Texture, GaussianDiffusion


def ddim_sample(model, diffusion, image_size, batch_size, channels, class_labels, device, ddim_steps=100):
    """DDIM sampling"""
    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    img = torch.randn((batch_size, channels, image_size, image_size), device=device)

    for i in tqdm(timesteps, desc='Generating'):
        t_tensor = torch.full((batch_size,), i, device=device, dtype=torch.long)
        predicted_noise = model(img, t_tensor, class_labels)

        alpha_t = diffusion.alphas_cumprod[i]
        alpha_t_prev = diffusion.alphas_cumprod[timesteps[timesteps.index(i) + 1]] if i != timesteps[-1] else torch.tensor(1.0, device=device)

        pred_x0 = (img - torch.sqrt(1 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)
        pred_x0 = torch.clamp(pred_x0, -1, 1)

        dir_xt = torch.sqrt(1 - alpha_t_prev) * predicted_noise
        img = torch.sqrt(alpha_t_prev) * pred_x0 + dir_xt

    return img


device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load checkpoint
checkpoint = torch.load('checkpoints/dit_texture_128_improved.pt', map_location=device)

# Create model
model = DiT_Texture(
    img_size=128,
    patch_size=8,
    in_channels=3,
    hidden_size=384,
    depth=8,
    num_heads=6,
    mlp_ratio=4.0,
    num_classes=47
).to(device)

# Load model weights
model.load_state_dict(checkpoint['model_state_dict'])
print(f"Loaded model from epoch {checkpoint['epoch']}")

# Setup diffusion
diffusion = GaussianDiffusion(timesteps=1000, beta_schedule='cosine')
diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)

# Test 1: Sample with regular model weights
print("\nTest 1: Sampling with regular model weights...")
model.eval()
with torch.no_grad():
    sample_classes = torch.arange(0, 4, device=device)
    samples = ddim_sample(model, diffusion, 128, 4, 3, sample_classes, device, ddim_steps=100)
    samples = (samples + 1) / 2
    save_image(samples, 'test_regular_weights.png', nrow=2)
    print("Saved test_regular_weights.png")

# Test 2: Sample with EMA weights if they exist
if checkpoint.get('ema_state_dict'):
    print("\nTest 2: Sampling with EMA weights...")

    # Apply EMA weights
    for name, param in model.named_parameters():
        if name in checkpoint['ema_state_dict']:
            param.data = checkpoint['ema_state_dict'][name]

    model.eval()
    with torch.no_grad():
        sample_classes = torch.arange(0, 4, device=device)
        samples = ddim_sample(model, diffusion, 128, 4, 3, sample_classes, device, ddim_steps=100)
        samples = (samples + 1) / 2
        save_image(samples, 'test_ema_weights.png', nrow=2)
        print("Saved test_ema_weights.png")
else:
    print("\nNo EMA weights in checkpoint")

print("\nCompare test_regular_weights.png vs test_ema_weights.png")
print("One should be good textures, one might be noise")
