
import torch

from transformer import TransformerBlock


transformer = TransformerBlock()


x = torch.randn(32, 64, 128)


output = transformer(x)


print("Input shape:", x.shape)
print("Output shape:", output.shape)


loss = output.mean()

loss.backward()

print("Backward propagation successful")


for name, parameter in transformer.named_parameters():

    if parameter.grad is None:
        print("Missing gradient:", name)

print("Transformer testing completed")
