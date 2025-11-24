"""
Multi-stage upscaling: 256 → 384 → 512 → 768 → 1024

Smaller resolution jumps work better with the model.
Each stage preserves more structure.
"""

import torch
from torchvision.utils import save_image
from PIL import Image
import torchvision.transforms as transforms
import argparse
from tqdm import tqdm

from dit_texture_rope import DiT_Texture_RoPE, GaussianDiffusion


CATEGORIES = [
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


def ddim_sample_img2img(model, diffusion, init_image, class_labels, device, strength=0.3, ddim_steps=50):
    """DDIM img2img sampling"""
    batch_size = init_image.shape[0]

    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    start_step = int(strength * len(timesteps))
    start_timestep = timesteps[0] if start_step >= len(timesteps) else timesteps[start_step]

    noise = torch.randn_like(init_image)
    t_start = torch.full((batch_size,), start_timestep, device=device, dtype=torch.long)
    img = diffusion.q_sample(init_image, t_start, noise=noise)

    start_idx = timesteps.index(start_timestep)

    for idx in range(start_idx):
        i = timesteps[idx]
        t_tensor = torch.full((batch_size,), i, device=device, dtype=torch.long)

        predicted_noise = model(img, t_tensor, class_labels)

        alpha_t = diffusion.alphas_cumprod[i]
        alpha_t_prev = diffusion.alphas_cumprod[timesteps[idx + 1]] if idx + 1 < len(timesteps) else torch.tensor(1.0, device=device)

        pred_x0 = (img - torch.sqrt(1 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)
        pred_x0 = torch.clamp(pred_x0, -1, 1)

        dir_xt = torch.sqrt(1 - alpha_t_prev) * predicted_noise
        img = torch.sqrt(alpha_t_prev) * pred_x0 + dir_xt

    return img


def tensor_to_pil(tensor):
    """Convert tensor to PIL Image"""
    tensor = (tensor + 1) / 2  # [-1, 1] -> [0, 1]
    tensor = tensor.clamp(0, 1)
    transform = transforms.ToPILImage()
    return transform(tensor.cpu())


def pil_to_tensor(pil_img, size):
    """Convert PIL to tensor at specific size"""
    transform = transforms.Compose([
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    return transform(pil_img)


def upscale_multistage(
    image_path,
    output_path,
    model,
    diffusion,
    device,
    target_size=512,
    texture_class=None,
    strength_per_stage=0.2,
    steps=50
):
    """
    Multi-stage upscaling with smaller resolution jumps

    256 → 384 → 512 → 768 → 1024
    """
    # Auto-detect class
    if texture_class is None:
        for cat in CATEGORIES:
            if cat in image_path:
                texture_class = cat
                break
        if texture_class is None:
            raise ValueError(f"Could not detect texture class from path: {image_path}")

    class_idx = CATEGORIES.index(texture_class)
    class_labels = torch.tensor([class_idx], device=device, dtype=torch.long)

    # Load original image
    original_img = Image.open(image_path).convert('RGB')

    # Define upscaling stages
    stages = []
    current = 256
    while current < target_size:
        current = min(int(current * 1.5), target_size)  # 1.5x each step
        current = (current // 8) * 8  # Round to multiple of 8
        stages.append(current)

    if stages[-1] != target_size:
        stages.append(target_size)

    print(f"Upscaling stages: 256 → {' → '.join(map(str, stages))}")

    current_img = original_img

    with torch.no_grad():
        for stage_size in tqdm(stages, desc="Upscaling"):
            # Convert to tensor at current stage size
            img_tensor = pil_to_tensor(current_img, stage_size).unsqueeze(0).to(device)

            # Refine with img2img
            refined_tensor = ddim_sample_img2img(
                model, diffusion, img_tensor, class_labels,
                device, strength_per_stage, steps
            )

            # Convert back to PIL for next stage
            current_img = tensor_to_pil(refined_tensor[0])

    # Save final result
    current_img.save(output_path, quality=95)


def main():
    parser = argparse.ArgumentParser(description='Multi-stage upscaling with DiT-RoPE')
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--size', type=int, default=512, help='Target size')
    parser.add_argument('--strength', type=float, default=0.2,
                        help='Strength per stage (0.15-0.25 recommended)')
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--checkpoint', type=str, default='checkpoints/dit_rope_256_step_2000000.pt')
    parser.add_argument('--class', dest='texture_class', type=str, default=None)

    args = parser.parse_args()

    # Validate size
    if args.size % 8 != 0:
        args.size = (args.size // 8) * 8
        print(f"Adjusted size to: {args.size}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Target size: {args.size}x{args.size}")
    print(f"Strength per stage: {args.strength}")

    # Load model
    print(f"\nLoading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint['config']

    model = DiT_Texture_RoPE(
        img_size=config['img_size'],
        patch_size=config['patch_size'],
        in_channels=config['in_channels'],
        hidden_size=config['hidden_size'],
        depth=config['depth'],
        num_heads=config['num_heads'],
        mlp_ratio=config['mlp_ratio'],
        num_classes=config['num_classes']
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Model loaded from step {checkpoint['step']}")

    # Create diffusion
    diffusion = GaussianDiffusion(
        timesteps=config['timesteps'],
        beta_schedule=config['beta_schedule']
    )
    diffusion.alphas_cumprod = diffusion.alphas_cumprod.to(device)
    diffusion.sqrt_alphas_cumprod = diffusion.sqrt_alphas_cumprod.to(device)
    diffusion.sqrt_one_minus_alphas_cumprod = diffusion.sqrt_one_minus_alphas_cumprod.to(device)

    # Upscale
    print(f"\nUpscaling: {args.input}")
    upscale_multistage(
        args.input, args.output, model, diffusion, device,
        args.size, args.texture_class, args.strength, args.steps
    )

    print(f"\nOutput saved to: {args.output}")
    print(f"Final size: {args.size}x{args.size}")


if __name__ == '__main__':
    main()
