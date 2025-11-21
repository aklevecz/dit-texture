"""
Convert existing checkpoint to improved training format
"""

import torch
import os

# Paths
old_checkpoint_path = 'checkpoints/dit_texture_128_checkpoint.pt'
new_checkpoint_path = 'checkpoints/dit_texture_128_improved.pt'

print("Converting checkpoint to improved format...")
print(f"Loading from: {old_checkpoint_path}")

# Load old checkpoint
checkpoint = torch.load(old_checkpoint_path)

# Create new checkpoint with scheduler and EMA support
new_checkpoint = {
    'epoch': checkpoint['epoch'],
    'model_state_dict': checkpoint['model_state_dict'],
    'optimizer_state_dict': checkpoint['optimizer_state_dict'],
    'loss': checkpoint.get('loss', 0.0),
    'config': checkpoint.get('config', {}),

    # Initialize new fields
    'scheduler_state_dict': None,  # Will be initialized by train_improved.py
    'ema_state_dict': None,        # Will be initialized by train_improved.py
}

# Save
os.makedirs('checkpoints', exist_ok=True)
torch.save(new_checkpoint, new_checkpoint_path)

print(f"Saved to: {new_checkpoint_path}")
print(f"Epoch: {checkpoint['epoch']}")
print(f"\nNow run: python train_improved.py")
print("It will continue from epoch {0} with improved training!".format(checkpoint['epoch'] + 1))
