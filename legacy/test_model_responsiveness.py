"""
Test if the model output actually changes based on input
"""
import torch
from dit_texture import DiT_Texture

device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = DiT_Texture(
    img_size=64, patch_size=8, in_channels=3,
    hidden_size=128, depth=4, num_heads=4,
    mlp_ratio=4.0, num_classes=1
).to(device)

# Load trained model
checkpoint = torch.load('prove_it_checkpoint.pt')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print(f"Loaded model from epoch {checkpoint['epoch']}")
print(f"Testing model responsiveness...\n")

# Test 1: Does output change with different inputs?
print("Test 1: Different inputs -> different outputs?")
x1 = torch.randn(1, 3, 64, 64, device=device)
x2 = torch.randn(1, 3, 64, 64, device=device)
t = torch.tensor([500], device=device)
y = torch.tensor([0], device=device)

with torch.no_grad():
    out1 = model(x1, t, y)
    out2 = model(x2, t, y)

diff = (out1 - out2).abs().mean()
print(f"  Input difference: {(x1 - x2).abs().mean():.4f}")
print(f"  Output difference: {diff:.4f}")
print(f"  {'PASS' if diff > 0.01 else 'FAIL - outputs too similar!'}")

# Test 2: Does output change with different timesteps?
print("\nTest 2: Different timesteps -> different outputs?")
x = torch.randn(1, 3, 64, 64, device=device)
t1 = torch.tensor([100], device=device)
t2 = torch.tensor([900], device=device)

with torch.no_grad():
    out_t1 = model(x, t1, y)
    out_t2 = model(x, t2, y)

diff_t = (out_t1 - out_t2).abs().mean()
print(f"  Output difference (t=100 vs t=900): {diff_t:.4f}")
print(f"  {'✓ PASS' if diff_t > 0.01 else '✗ FAIL - not responding to timestep!'}")

# Test 3: Check gradient flow
print("\nTest 3: Gradients flowing properly?")
model.train()
x = torch.randn(1, 3, 64, 64, device=device)
t = torch.tensor([500], device=device)
y = torch.tensor([0], device=device)
target = torch.randn(1, 3, 64, 64, device=device)

output = model(x, t, y)
loss = torch.nn.functional.mse_loss(output, target)
loss.backward()

# Check gradients
grad_norms = []
for name, param in model.named_parameters():
    if param.grad is not None:
        grad_norms.append(param.grad.norm().item())

print(f"  Mean gradient norm: {sum(grad_norms)/len(grad_norms):.6f}")
print(f"  Max gradient norm: {max(grad_norms):.6f}")
print(f"  {'✓ PASS' if max(grad_norms) > 1e-8 else '✗ FAIL - no gradients!'}")

# Test 4: Is the model stuck?
print("\nTest 4: Does training update the weights?")
model.train()
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)

# Get initial weight
initial_weight = model.final_layer.linear.weight.clone()

# Do 10 training steps
for _ in range(10):
    x = torch.randn(1, 3, 64, 64, device=device)
    t = torch.randint(0, 1000, (1,), device=device)
    target = torch.randn(1, 3, 64, 64, device=device)

    output = model(x, t, y)
    loss = torch.nn.functional.mse_loss(output, target)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# Check if weights changed
final_weight = model.final_layer.linear.weight
weight_change = (final_weight - initial_weight).abs().mean()
print(f"  Weight change after 10 steps: {weight_change:.8f}")
print(f"  {'✓ PASS - weights updating' if weight_change > 1e-8 else '✗ FAIL - weights frozen!'}")

print("\n" + "="*60)
print("If all tests pass, the model CAN learn but needs different approach")
print("If any test fails, there's a fundamental bug")
print("="*60)
