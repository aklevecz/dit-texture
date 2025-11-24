# Noise Blending for Texture Animation

## Overview
This approach creates smooth, visually interesting texture animations by blending multiple noise sources with evolving weights. The key innovation is using **high-power sine waves** to create sharp transitions where one noise source dominates at a time, while maintaining smooth evolution.

## Best Working Solution: `noise_blend.py`

### Key Parameters
```bash
python noise_blend.py \
  --checkpoint checkpoints/dit_texture_128_checkpoint_1.pt \
  --texture striped \
  --num_noise_sources 5 \
  --frames 200
```

### How It Works

1. **Generate Noise Pool**: Creates N distinct noise samples with different random seeds
   ```python
   for i in range(num_noise_sources):
       seed = seed_start + (i * seed_step)
       torch.manual_seed(seed)
       noise = torch.randn(1, 3, img_size, img_size, device=device)
       noise_pool.append(noise)
   ```

2. **Evolving Blend Weights**: Uses sine waves at different frequencies, raised to **6th power**
   ```python
   for i in range(num_noises):
       phase = (i / num_noises) * 2 * np.pi
       freq = 0.5 + (i * 0.3)
       # High power (6) makes one source dominate at a time
       w = np.sin(2 * np.pi * freq * (frame_idx / num_frames) + phase) ** 6
   ```

3. **Normalize Weights**: Ensures weights sum to 1.0
   ```python
   weights = np.array(weights)
   weights = weights / weights.sum()
   ```

4. **Blend and Renormalize**: Combines noise sources and restores magnitude
   ```python
   blended = sum(w * noise for w, noise in zip(weights, noise_pool))

   # Renormalize to preserve noise magnitude and detail
   current_std = blended.std()
   if current_std > 1e-6:
       blended = blended * (1.0 / current_std)
   ```

## Why This Works

### The Power of 6
- **Low power (^2)**: Too smooth, barely visible changes - all sources blend equally
- **High power (^6)**: Sharp transitions - one source dominates, then transitions to next
- Result: Continuous evolution with **perceptible frame-to-frame variation**

### Renormalization
Without renormalization, blending multiple noise sources causes:
- Averaged noise → softer → less detail
- Muted colors and contrast

With renormalization (std=1.0):
- Preserves high-frequency detail
- Sharp, vibrant textures
- Maintains visual quality throughout

### Class Conditioning Constraint
The DiT model's class label strongly constrains the output:
- Same class + different noise = variations of same texture type
- Noise space exploration alone gives only **subtle** variations
- **Solution**: Blend multiple distinct noise sources to amplify differences

## Comparison to Other Approaches

### ❌ Continuous Walk (`continuous_walk.py`)
- Takes small steps through noise space
- **Problem**: Changes too subtle to perceive
- Even with large step sizes (3.0+), variations minimal

### ❌ Smooth Sine Blending (power=2)
- All noise sources contribute equally at all times
- **Problem**: Averaging reduces detail and creates muted results

### ✅ Sharp Sine Blending (power=6)
- One noise source dominates at each moment
- Smooth transitions between dominant sources
- **Result**: Clear visual variation while maintaining smoothness

### ✅ Discrete Slideshow (`texture_slideshow.py`)
- Shows distinct variations without interpolation
- Good for showing diversity, but lacks smoothness
- **Use case**: When you want to see all variations clearly

## Output Structure
```
noise_blend_sharp/
├── frames/
│   ├── frame_0000.png
│   ├── frame_0001.png
│   └── ...
├── striped_blend.mp4       # Animated video
└── striped_blend_grid.png  # Grid showing sampled frames
```

## Recommended Settings

### For Smooth Evolution
- `num_noise_sources`: 5-7 (more = more variety)
- `frames`: 200+ (longer = smoother)
- Power in sine: 6 (in code)

### For More Dramatic Changes
- Increase `seed_step`: Larger gaps = more different noise sources
- Increase power: ^8 or ^10 for even sharper transitions
- Fewer `num_noise_sources`: Less blending between fewer sources

## Example Results

### Striped Texture
- Orientation shifts (horizontal → diagonal → vertical)
- Thickness varies (tight spacing → wide gaps)
- Pattern complexity changes
- Color variations (brown → blue → purple tones)

All while maintaining the fundamental "striped" character.

## Technical Notes

### Why Not Linear Interpolation?
- Slerp (spherical linear interpolation) between two points creates imperceptible changes
- The noise space is high-dimensional (1×3×128×128 = 49,152 dimensions)
- Small movements in this space don't translate to visible differences after denoising

### Why Multiple Sources?
- Blending 5+ sources creates a richer space of variations
- Different frequencies ensure sources dominate at different times
- Phase offsets prevent all sources from peaking simultaneously

### Noise Magnitude Matters
- Standard Gaussian noise: mean=0, std=1.0
- Blending without renormalization: std drops to ~0.4-0.6
- Lower std → less detail in generated images
- **Solution**: Force blended noise back to std=1.0

## Future Improvements

### Possible Enhancements
1. **Adaptive power**: Vary the power over time (start smooth, get sharper)
2. **Manual weight curves**: Replace sine waves with custom weight trajectories
3. **Perceptual metrics**: Use image similarity to ensure visible changes
4. **Cross-texture blending**: Apply same technique across different texture classes

### Known Limitations
- Still constrained by class label (won't create fundamentally different textures)
- Requires good initial noise seeds (some combinations work better than others)
- Video length limited by generation time (~2 seconds per frame with DDIM)
