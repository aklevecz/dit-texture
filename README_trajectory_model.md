# Noise Trajectory Model Training Plan

## Concept
Train a small neural network to generate smooth, interesting noise trajectories that can be fed to the DiT model for texture generation.

## Why This Approach?

### Advantages over 3D Noise
- **Learned interestingness**: Can learn what kinds of noise evolutions produce visually engaging texture changes
- **Conditional control**: Can be conditioned on desired properties (variation speed, diversity, etc.)
- **Compact**: Small model (~1-10M parameters) vs entire DiT retraining
- **Flexible**: Works with existing pre-trained DiT model

### Comparison to Video-Aware DiT
- **Much faster to train**: Days vs weeks
- **Smaller dataset needed**: Can use synthetic data from 3D noise
- **Modular**: Can swap trajectory models without retraining DiT
- **Less risky**: DiT stays frozen, only trajectory model learns

## Architecture Design

### Input/Output
```python
Input:
  - current_noise: (1, 3, 128, 128)
  - optional: direction_hint (scalar or vector)
  - optional: step_size (how far to move)

Output:
  - next_noise: (1, 3, 128, 128)
```

### Model Options

#### Option 1: Simple MLP-based
```python
class NoiseTrajectoryMLP(nn.Module):
    def __init__(self):
        # Flatten noise -> MLP -> reshape
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3*128*128, 2048),
            nn.ReLU(),
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Linear(1024, 2048),
            nn.ReLU(),
            nn.Linear(2048, 3*128*128),
            nn.Unflatten(1, (3, 128, 128))
        )
```
**Pros**: Simple, fast
**Cons**: Doesn't leverage spatial structure

#### Option 2: CNN-based (Recommended)
```python
class NoiseTrajectoryConv(nn.Module):
    def __init__(self):
        # U-Net style: encode noise -> bottleneck -> decode next
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),  # 64x64
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), # 32x32
            nn.ReLU(),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1), # 64x64
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),  # 128x128
            nn.ReLU(),
            nn.Conv2d(64, 3, 3, padding=1),
        )
```
**Pros**: Respects spatial structure, more parameter efficient
**Cons**: Slightly more complex

#### Option 3: Residual-based
```python
# Predict delta instead of full next noise
next_noise = current_noise + trajectory_model(current_noise)
```
**Pros**: Easier to learn (smaller target), enforces smoothness
**Cons**: Might be too constrained

## Training Data Generation

### Synthetic from 3D Simplex
```python
# Generate smooth trajectories using 3D noise
for trajectory in range(num_trajectories):
    z_start = random.uniform(0, 1000)
    step_size = random.uniform(0.01, 0.2)

    for t in range(sequence_length):
        noise_t = sample_3d_simplex(z=z_start + t*step_size)
        noise_t_plus_1 = sample_3d_simplex(z=z_start + (t+1)*step_size)

        dataset.append((noise_t, noise_t_plus_1))
```

### Diversity Augmentation
- Vary `step_size`: teach both slow and fast evolution
- Vary `scale`: different levels of spatial detail
- Multiple `seeds`: different noise patterns
- Different `directions`: random walks through 3D space

### Dataset Size
- **Small**: 10K pairs (~1 hour generation)
- **Medium**: 100K pairs (~10 hours generation)
- **Large**: 1M pairs (~100 hours generation)

Start small, scale up if needed.

## Loss Functions

### 1. Reconstruction Loss (Base)
```python
loss_mse = F.mse_loss(predicted_noise, target_noise)
```

### 2. Smoothness Loss
```python
# Ensure consecutive predictions are smooth
loss_smooth = torch.mean((predicted_noise - current_noise)**2)
```

### 3. Perceptual Loss (Advanced)
```python
# Use DiT encoder to measure perceptual similarity
# Ensure noise changes produce visible texture changes
with torch.no_grad():
    diff_current = dit_encode(current_noise)
    diff_predicted = dit_encode(predicted_noise)

loss_perceptual = F.mse_loss(diff_predicted, target_diff)
```

### 4. Diversity Loss
```python
# Encourage variation - penalize if predictions are too similar to input
loss_diversity = -torch.mean((predicted_noise - current_noise)**2)
# Weight this carefully to balance smoothness vs diversity
```

### Combined Loss
```python
loss = (
    1.0 * loss_mse +
    0.1 * loss_smooth +
    0.5 * loss_perceptual +
    0.01 * loss_diversity
)
```

## Training Pipeline

### 1. Data Generation
```bash
python generate_trajectory_dataset.py \
  --num_trajectories 1000 \
  --sequence_length 100 \
  --output trajectory_dataset.pt
```

### 2. Training
```bash
python train_trajectory_model.py \
  --dataset trajectory_dataset.pt \
  --architecture conv \
  --epochs 100 \
  --batch_size 32 \
  --lr 1e-4
```

### 3. Evaluation
```python
# Generate test sequence using trained model
# Compare to:
# - Random walk (baseline)
# - 3D simplex (current best)
# - Trained trajectory model (new)

# Metrics:
# - Visual smoothness (human eval)
# - Perceptual diversity (LPIPS between frames)
# - Texture quality (FID with real textures)
```

## Integration with DiT

### Usage
```python
# Instead of random or simplex noise
trajectory_model = load_trajectory_model('checkpoints/trajectory.pt')
noise = initial_noise()

for frame in range(num_frames):
    # Generate texture
    texture = dit_model(noise, class_label)
    save(texture)

    # Get next noise from trajectory model
    noise = trajectory_model(noise)
```

### Conditional Generation
```python
# Control the trajectory
noise_next = trajectory_model(
    noise_current,
    step_size=0.1,  # how far to move
    direction='random',  # or specific direction vector
)
```

## Advanced: Reinforcement Learning (Optional)

Instead of supervised learning from synthetic data, use RL to directly optimize for "interesting" trajectories:

### Reward Function
- **Diversity**: Encourage visible texture changes
- **Smoothness**: Penalize jarring transitions
- **Quality**: Maintain high texture quality scores
- **User preference**: Learn from human feedback

This is more complex but could find truly novel trajectories that simplex noise can't discover.

## Implementation Timeline

### Week 1: Data Generation
- [ ] Implement dataset generation from 3D simplex
- [ ] Generate 10K training pairs
- [ ] Visualize samples to verify quality

### Week 2: Model Training
- [ ] Implement trajectory model architecture
- [ ] Train on synthetic data
- [ ] Evaluate on held-out noise

### Week 3: Integration & Comparison
- [ ] Integrate with texture generation pipeline
- [ ] Compare: random → simplex → learned
- [ ] Generate comparison videos

### Week 4: Refinement (if needed)
- [ ] Tune loss weights
- [ ] Try different architectures
- [ ] Scale up dataset if beneficial

## Expected Results

### Best Case
- Trajectory model learns non-trivial paths through noise space
- Generates more interesting evolution than simplex noise
- Enables controllable variation (speed, diversity)

### Realistic Case
- Performs similar to simplex noise (already very good)
- Provides flexibility for conditional control
- Serves as foundation for future improvements

### Worst Case
- Doesn't outperform simplex noise
- Still useful for understanding noise space structure
- Can inform future architecture choices

## Next Steps After Training

1. **Conditioning**: Add controls for variation type
2. **Optimization**: Distill to smaller/faster model
3. **Video DiT**: Use trajectory model to inform full temporal DiT training
4. **Cross-texture**: Extend to smooth cross-class transitions
