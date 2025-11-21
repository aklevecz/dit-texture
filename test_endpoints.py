"""
Test that the endpoints (first and last frame) look correct
"""

import torch
from torchvision.utils import save_image
import os

from dit_texture import DiT_Texture, GaussianDiffusion


def ddim_sample(model, diffusion, noise, class_label, device, ddim_steps=100):
    """Simple DDIM sampling"""
    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    img = noise.clone()

    for i in timesteps:
        t_tensor = torch.full((img.shape[0],), i, device=device, dtype=torch.long)

        with torch.no_grad():
            predicted_noise = model(img, t_tensor, class_label)

        alpha_t = diffusion.alphas_cumprod[i]
        alpha_t_prev = diffusion.alphas_cumprod[timesteps[timesteps.index(i) + 1]] if i != timesteps[-1] else torch.tensor(1.0, device=device)

        pred_x0 = (img - torch.sqrt(1 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)
        pred_x0 = torch.clamp(pred_x0, -1, 1)

        dir_xt = torch.sqrt(1 - alpha_t_prev) * predicted_noise
        img = torch.sqrt(alpha_t_prev) * pred_x0 + dir_xt

    return img


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Load model
checkpoint = torch.load('checkpoints/dit_texture_128_checkpoint_1.pt', map_location=device)
config = checkpoint.get('config', {})

model = DiT_Texture(
    img_size=config.get('img_size', 128),
    patch_size=config.get('patch_size', 8),
    in_channels=3,
    hidden_size=config.get('hidden_size', 384),
    depth=config.get('depth', 8),
    num_heads=config.get('num_heads', 6),
    mlp_ratio=4.0,
    num_classes=config.get('num_classes', 47)
).to(device)

model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Setup diffusion
diffusion = GaussianDiffusion(timesteps=1000, beta_schedule='cosine')
diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)

# Test striped (class 41) and dotted (class 10)
TEXTURE_CATEGORIES = [
    'banded', 'blotchy', 'braided', 'bubbly', 'bumpy', 'chequered',
    'cobwebbed', 'cracked', 'crosshatched', 'crystalline', 'dotted',
    'fibrous', 'flecked', 'freckled', 'frilly', 'gauzy', 'grid',
    'grooved', 'honeycombed', 'interlaced', 'knitted', 'lacelike',
    'lined', 'marbled', 'matted', 'meshed', 'paisley', 'perforated',
    'pitted', 'pleated', 'polka-dotted', 'porous', 'potholed',
    'scaly', 'smeared', 'spiralled', 'sprinkled', 'stained',
    'stratified', 'striped', 'studded', 'swirly', 'veined',
    'waffled', 'woven', 'wrinkled', 'zigzagged'
]

striped_idx = TEXTURE_CATEGORIES.index('striped')
dotted_idx = TEXTURE_CATEGORIES.index('dotted')

print(f"\nstriped = class {striped_idx}")
print(f"dotted = class {dotted_idx}")

# Generate with seed 42
torch.manual_seed(42)
noise1 = torch.randn(1, 3, 128, 128, device=device)

torch.manual_seed(123)
noise2 = torch.randn(1, 3, 128, 128, device=device)

print("\nGenerating striped texture...")
with torch.no_grad():
    striped_img = ddim_sample(model, diffusion, noise1, torch.tensor([striped_idx], device=device), device, ddim_steps=100)

print("Generating dotted texture...")
with torch.no_grad():
    dotted_img = ddim_sample(model, diffusion, noise2, torch.tensor([dotted_idx], device=device), device, ddim_steps=100)

# Save
striped_img = (striped_img + 1) / 2
dotted_img = (dotted_img + 1) / 2

save_image(striped_img, 'test_striped.png')
save_image(dotted_img, 'test_dotted.png')

print("\nSaved:")
print("  test_striped.png")
print("  test_dotted.png")
print("\nDo these look correct? If YES, the interpolation script has a bug.")
print("If NO, there's a problem with the checkpoint or model.")
