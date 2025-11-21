# Texture Generation with Diffusion Transformers

Generate high-quality, diverse textures using a Diffusion Transformer trained on the Describable Textures Dataset.

## What's Different from CIFAR-10?

### 1. **Class Conditioning**
```python
# The model now takes class labels
model(noisy_image, timestep, texture_class)

# You can generate specific textures
generate("woven")  # → fabric texture
generate("grooved") # → wood texture
generate("studded") # → metal texture
```

### 2. **Label Embedding**
```python
self.y_embedder = LabelEmbedding(num_classes, hidden_size)
```

This learns embeddings for each of the 47 texture categories.

### 3. **Combined Conditioning**
```python
t_emb = self.t_embedder(t)  # Timestep embedding
y_emb = self.y_embedder(y)  # Class embedding
c = t_emb + y_emb            # Combined conditioning
```

Both timestep AND class control the generation through adaLN.

---

## Setup

### 1. Download the Dataset

```bash
# Download DTD dataset
wget https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz

# Extract
tar -xzf dtd-r1.0.1.tar.gz -C /home/claude/data/

# Verify structure
ls /home/claude/data/dtd/images/
# Should see: banded/ blotchy/ braided/ ... etc
```

### 2. Install Dependencies

```bash
pip install torch torchvision matplotlib pillow tqdm --break-system-packages
```

---

## Training

```bash
python dit_texture.py
```

**Training details:**
- Dataset: 5,640 texture images, 47 categories
- Image size: 64×64
- Batch size: 64
- Training time: ~2-3 hours on 4090 for 100 epochs
- Model size: ~33M parameters

**What it learns:**
- How to generate textures from noise
- Which visual patterns correspond to each texture category
- How to create variations within each category

---

## Generating Textures

```bash
python sample_textures.py
```

This will:
1. Generate 4 variations of wooden, fabric, metal, and stone textures
2. Generate one sample from all 47 categories
3. Create a tileable texture

---

## Texture Categories (47 total)

The DTD dataset includes:

**Patterns:** banded, chequered, grid, lined, polka-dotted, striped, zigzagged

**Surfaces:** bumpy, cracked, pitted, scaly, wrinkled, grooved, pleated

**Materials:** braided, woven, knitted, meshed, lacelike, fibrous

**Textures:** blotchy, dotted, flecked, freckled, marbled, smeared, sprinkled, stained

**Structures:** cobwebbed, crystalline, honeycombed, interlaced, paisley, spiralled, swirly, veined

... and more!

---

## Cool Experiments

### 1. **Generate Specific Textures**

```python
from sample_textures import generate_specific_textures

# Generate wood textures
generate_specific_textures(model, ['grooved'], num_samples_per_class=16)

# Generate fabric textures  
generate_specific_textures(model, ['woven', 'knitted'], num_samples_per_class=8)
```

### 2. **Texture Interpolation**

Modify `sample_textures.py` to interpolate between two texture types:

```python
# Interpolate between wood and metal
labels = torch.linspace(0, 46, steps=10)  # Interpolate class embeddings
```

### 3. **Infinite Variations**

Generate unlimited variations of any texture:

```python
for i in range(100):
    generate_specific_textures(model, ['woven'], num_samples_per_class=1)
```

Each one will be unique!

### 4. **Custom Combinations**

Train on your own texture dataset:
- Collect 50-100 images per category
- Organize like: `/data/my_textures/category1/*.jpg`
- Update `TextureDataset.CATEGORIES`
- Train!

---

## How It Works

### Training Phase

1. **Load texture image** (e.g., a woven fabric)
2. **Add noise** at random timestep t
3. **Model predicts noise**, conditioned on:
   - Timestep t
   - Class label (e.g., "woven")
4. **Compare prediction to actual noise**
5. **Backprop** adjusts weights

Over time, the model learns:
- What "woven" textures look like
- How to denoise them at each timestep
- How to generate infinite variations

### Generation Phase

1. **Start with pure noise**
2. **Pick a class** (e.g., "grooved" for wood)
3. **Denoise step by step**, conditioned on class
4. **Result:** A new texture of that type

---

## Understanding the Code

### Key Addition: Class Conditioning

**In `__init__`:**
```python
self.y_embedder = LabelEmbedding(num_classes, hidden_size)
```

Creates learned embeddings for each texture category.

**In `forward`:**
```python
t_emb = self.t_embedder(t)  # "What timestep?"
y_emb = self.y_embedder(y)  # "What texture type?"
c = t_emb + y_emb            # Combine both
```

The combined conditioning `c` goes through adaLN to control the transformer blocks.

### Why This Works

The model learns that:
- `y_emb` for "woven" → produces fabric-like patterns
- `y_emb` for "grooved" → produces wood-like patterns
- `t_emb` for t=900 → removes lots of noise
- `t_emb` for t=50 → removes little noise

The transformer learns to generate the right texture at the right denoising level.

---

## Practical Applications

1. **Game Development**
   - Generate infinite texture variations
   - Never repeat textures
   - Procedural material generation

2. **3D Modeling**
   - Create custom materials
   - Texture synthesis for PBR workflows

3. **Research**
   - Study how diffusion models learn visual patterns
   - Experiment with conditioning mechanisms

4. **Art**
   - Generate abstract patterns
   - Create unique backgrounds
   - Texture design inspiration

---

## Comparison to CIFAR-10 DiT

| Feature | CIFAR-10 | Textures |
|---------|----------|----------|
| **Conditioning** | None (unconditional) | Class labels (47 categories) |
| **Image size** | 32×32 | 64×64 |
| **Dataset size** | 50,000 images | 5,640 images |
| **Use case** | Learn DiT basics | Generate useful textures |
| **Difficulty** | Easier (smaller images) | Slightly harder (less data) |

---

## Tips for Best Results

1. **Train longer** - 200+ epochs for best quality
2. **Increase model size** - Try `hidden_size=512` or `depth=18`
3. **Data augmentation** - Random crops, flips, rotations
4. **Learning rate schedule** - Cosine annealing helps
5. **Class balancing** - Ensure similar number of samples per class

---

## Next Steps

Once you're comfortable with textures:

1. **Add more conditioning**
   - Color hints
   - Size control
   - Style parameters

2. **Improve tileability**
   - Train with periodic padding
   - Use circular convolutions

3. **Higher resolution**
   - Train at 128×128 or 256×256
   - Use progressive growing

4. **Try other datasets**
   - Materials (metal, wood, stone)
   - Patterns (geometric, organic)
   - Your own custom textures

---

## Troubleshooting

**Out of memory?**
- Reduce batch size to 32 or 16
- Reduce image size to 48×48

**Poor quality?**
- Train longer (200+ epochs)
- Check if dataset loaded correctly
- Try different learning rates (5e-5 to 5e-4)

**All textures look the same?**
- Model may not be learning class conditioning
- Check that labels are being passed correctly
- Increase `hidden_size` for more capacity

---

## Resources

- **DTD Dataset:** https://www.robots.ox.ac.uk/~vgg/data/dtd/
- **DiT Paper:** https://arxiv.org/abs/2212.09748
- **Diffusion Models:** https://arxiv.org/abs/2006.11239

Happy texture generating! 🎨