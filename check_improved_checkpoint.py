"""
Check what's in the improved checkpoint
"""
import torch

checkpoint_path = 'checkpoints/dit_texture_128_improved.pt'

print("Loading checkpoint...")
checkpoint = torch.load(checkpoint_path)

print(f"\nEpoch: {checkpoint['epoch']}")
print(f"Loss: {checkpoint['loss']:.6f}")

# Check if model weights are reasonable
model_state = checkpoint['model_state_dict']
first_param_name = list(model_state.keys())[0]
first_param = model_state[first_param_name]

print(f"\nFirst parameter: {first_param_name}")
print(f"  Shape: {first_param.shape}")
print(f"  Mean: {first_param.mean().item():.6f}")
print(f"  Std: {first_param.std().item():.6f}")
print(f"  Min: {first_param.min().item():.6f}")
print(f"  Max: {first_param.max().item():.6f}")

# Check EMA if it exists
if checkpoint.get('ema_state_dict'):
    ema_state = checkpoint['ema_state_dict']
    if first_param_name in ema_state:
        ema_param = ema_state[first_param_name]
        print(f"\nEMA version of same parameter:")
        print(f"  Mean: {ema_param.mean().item():.6f}")
        print(f"  Std: {ema_param.std().item():.6f}")
        print(f"  Difference from model: {(ema_param - first_param).abs().mean().item():.6f}")
else:
    print("\nNo EMA state in checkpoint")

# Check final layer (should NOT be all zeros)
final_layer_weight = model_state.get('final_layer.linear.weight')
if final_layer_weight is not None:
    print(f"\nFinal layer weight:")
    print(f"  Mean: {final_layer_weight.mean().item():.6f}")
    print(f"  Std: {final_layer_weight.std().item():.6f}")
    if final_layer_weight.abs().max() < 1e-6:
        print("  WARNING: Final layer is all zeros! Model will output zeros!")
else:
    print("\nFinal layer not found in checkpoint")
