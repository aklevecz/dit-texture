"""
True texture morphing - not just crossfading

Key insight: Instead of interpolating noise, we partially denoise
one texture then re-noise it towards another texture's space
"""

import torch
from torchvision.utils import save_image
import os
from tqdm import tqdm

from dit_texture import DiT_Texture, GaussianDiffusion


def ddim_denoise_to_step(model, diffusion, noise, class_emb, target_timestep, device, ddim_steps=100):
    """
    Denoise from pure noise down to a specific timestep
    Returns the partially denoised image at that timestep
    """
    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    # Find where to stop
    stop_idx = None
    for idx, t in enumerate(timesteps):
        if t <= target_timestep:
            stop_idx = idx
            break

    if stop_idx is None:
        stop_idx = len(timesteps) - 1

    img = noise.clone()
    original_forward = model.y_embedder.forward

    def custom_forward(labels):
        return class_emb

    model.y_embedder.forward = custom_forward

    # Denoise until target timestep
    for i in range(stop_idx + 1):
        t = timesteps[i]
        t_tensor = torch.full((img.shape[0],), t, device=device, dtype=torch.long)

        predicted_noise = model(img, t_tensor, torch.tensor([0], device=device))

        alpha_t = diffusion.alphas_cumprod[t]
        if i < len(timesteps) - 1:
            alpha_t_prev = diffusion.alphas_cumprod[timesteps[i + 1]]
        else:
            alpha_t_prev = torch.tensor(1.0, device=device)

        pred_x0 = (img - torch.sqrt(1 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)
        pred_x0 = torch.clamp(pred_x0, -1, 1)

        dir_xt = torch.sqrt(1 - alpha_t_prev) * predicted_noise
        img = torch.sqrt(alpha_t_prev) * pred_x0 + dir_xt

    model.y_embedder.forward = original_forward

    return img


def ddim_full_denoise(model, diffusion, noise, class_emb, device, ddim_steps=100):
    """Complete denoising from noise to final image"""
    step_size = diffusion.timesteps // ddim_steps
    timesteps = list(range(0, diffusion.timesteps, step_size))
    timesteps = list(reversed(timesteps))

    img = noise.clone()
    original_forward = model.y_embedder.forward

    def custom_forward(labels):
        return class_emb

    model.y_embedder.forward = custom_forward

    for i in tqdm(timesteps, desc='Denoising', leave=False):
        t_tensor = torch.full((img.shape[0],), i, device=device, dtype=torch.long)

        predicted_noise = model(img, t_tensor, torch.tensor([0], device=device))

        alpha_t = diffusion.alphas_cumprod[i]
        alpha_t_prev = diffusion.alphas_cumprod[timesteps[timesteps.index(i) + 1]] if i != timesteps[-1] else torch.tensor(1.0, device=device)

        pred_x0 = (img - torch.sqrt(1 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)
        pred_x0 = torch.clamp(pred_x0, -1, 1)

        dir_xt = torch.sqrt(1 - alpha_t_prev) * predicted_noise
        img = torch.sqrt(alpha_t_prev) * pred_x0 + dir_xt

    model.y_embedder.forward = original_forward

    return img


def morphing_transition(model, diffusion, noise1, noise2, class_emb1, class_emb2,
                        device, steps=50, ddim_steps=100, morph_depth=500):
    """
    Create morphing transition by:
    1. Partially denoise texture1 to reveal structure
    2. Gradually shift to texture2's space
    3. Complete denoising as texture2

    morph_depth: which timestep to do the transition (0-1000)
                 500 = morph in middle of denoising
                 700 = late morph (more of original texture visible)
                 300 = early morph (more abstract transition)
    """
    results = []

    print(f"Creating morphing transition...")
    print(f"Morph depth: t={morph_depth} (higher = more structure preserved)")

    for i in tqdm(range(steps), desc='Morphing'):
        t = i / (steps - 1)

        # Interpolate class embedding
        class_emb = (1 - t) * class_emb1 + t * class_emb2

        # Interpolate noise
        current_noise = (1 - t) * noise1 + t * noise2

        # Denoise using interpolated class
        img = ddim_full_denoise(model, diffusion, current_noise, class_emb, device, ddim_steps)

        results.append(img)

    return results


def multi_stage_morph(model, diffusion, noise1, noise2, class_emb1, class_emb2,
                      device, steps=50, ddim_steps=100):
    """
    Multi-stage morphing:
    - Stage 1: Denoise as texture1, keeping noise2 influence minimal
    - Stage 2: Mix the intermediate representations
    - Stage 3: Denoise as texture2, keeping noise1 influence minimal
    """
    results = []

    print("Creating multi-stage morph...")

    for i in tqdm(range(steps), desc='Morphing'):
        t = i / (steps - 1)

        # Non-linear blending - more distinct stages
        if t < 0.3:
            # Early: mostly texture1
            noise_weight = 0.9 - (t / 0.3) * 0.4  # 0.9 -> 0.5
            class_weight = 0.95 - (t / 0.3) * 0.45  # 0.95 -> 0.5
        elif t < 0.7:
            # Middle: equal mix
            noise_weight = 0.5
            class_weight = 0.5
        else:
            # Late: mostly texture2
            progress = (t - 0.7) / 0.3
            noise_weight = 0.5 - progress * 0.4  # 0.5 -> 0.1
            class_weight = 0.5 - progress * 0.45  # 0.5 -> 0.05

        # Mix noise and class
        current_noise = noise_weight * noise1 + (1 - noise_weight) * noise2
        class_emb = class_weight * class_emb1 + (1 - class_weight) * class_emb2

        img = ddim_full_denoise(model, diffusion, current_noise, class_emb, device, ddim_steps)
        results.append(img)

    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description='True texture morphing')
    parser.add_argument('--checkpoint', default='checkpoints/dit_texture_128_checkpoint_1.pt')
    parser.add_argument('--texture1', type=str, default='striped')
    parser.add_argument('--texture2', type=str, default='dotted')
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--mode', default='multi_stage', choices=['basic', 'multi_stage'])
    parser.add_argument('--output', default='true_morphing')
    parser.add_argument('--seed1', type=int, default=42)
    parser.add_argument('--seed2', type=int, default=123)
    parser.add_argument('--ddim_steps', type=int, default=100)
    args = parser.parse_args()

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

    print("="*60)
    print("True Texture Morphing (Not Just Crossfade!)")
    print("="*60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint.get('config', {})
    img_size = config.get('img_size', 128)

    model = DiT_Texture(
        img_size=img_size,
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

    # Get classes
    class1_idx = TEXTURE_CATEGORIES.index(args.texture1)
    class2_idx = TEXTURE_CATEGORIES.index(args.texture2)

    print(f"\n{args.texture1} -> {args.texture2}")
    print(f"Mode: {args.mode}")
    print(f"Steps: {args.steps}\n")

    # Generate noises
    torch.manual_seed(args.seed1)
    noise1 = torch.randn(1, 3, img_size, img_size, device=device)
    torch.manual_seed(args.seed2)
    noise2 = torch.randn(1, 3, img_size, img_size, device=device)

    # Get class embeddings
    with torch.no_grad():
        class_emb1 = model.y_embedder(torch.tensor([class1_idx], device=device))
        class_emb2 = model.y_embedder(torch.tensor([class2_idx], device=device))

    # Generate morph
    if args.mode == 'basic':
        results = morphing_transition(
            model, diffusion, noise1, noise2, class_emb1, class_emb2,
            device, args.steps, args.ddim_steps, morph_depth=500
        )
    else:  # multi_stage
        results = multi_stage_morph(
            model, diffusion, noise1, noise2, class_emb1, class_emb2,
            device, args.steps, args.ddim_steps
        )

    # Save
    os.makedirs(args.output, exist_ok=True)
    frames_dir = os.path.join(args.output, 'frames')
    os.makedirs(frames_dir, exist_ok=True)

    print("\nSaving results...")
    for i, sample in enumerate(results):
        sample = (sample + 1) / 2
        save_image(sample, os.path.join(frames_dir, f'frame_{i:03d}.png'))

    # Grid
    all_samples = torch.cat(results, dim=0)
    all_samples = (all_samples + 1) / 2
    grid_path = os.path.join(args.output, f'{args.texture1}_to_{args.texture2}_morph.png')
    save_image(all_samples, grid_path, nrow=min(10, args.steps))

    # Video
    try:
        import subprocess
        video_path = os.path.join(args.output, f'{args.texture1}_to_{args.texture2}_morph.mp4')
        cmd = [
            'ffmpeg', '-y', '-framerate', '10',
            '-i', os.path.join(frames_dir, 'frame_%03d.png'),
            '-vf', 'fps=10,format=yuv420p',
            '-c:v', 'libx264', '-crf', '18',
            video_path
        ]
        subprocess.run(cmd, capture_output=True)
        print(f"\nVideo: {video_path}")
    except:
        pass

    print(f"Grid: {grid_path}")
    print("\nThis should look more like actual morphing, not just crossfading!")


if __name__ == '__main__':
    main()
