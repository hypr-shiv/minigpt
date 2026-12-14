
import torch

from attention import CausalSelfAttention

# Create attention module
attention = CausalSelfAttention()

# Dummy embedding input
x = torch.randn(32, 64, 128)

# Forward pass
output = attention(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)

loss = output.mean()
loss.backward()

print("Attention gradients calculated successfully")
