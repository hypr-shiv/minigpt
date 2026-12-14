
import torch

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
        
        
from model.gpt import GPTLanguageModel


model = GPTLanguageModel(
    vocab_size=65,
    num_layers=4
)


input_ids = torch.randint(0, 65, (2, 10))


targets = torch.randint(0, 65, (2, 10))


logits, loss = model(input_ids, targets)

print("Input shape:", input_ids.shape)
print("Logits shape:", logits.shape)
print("Loss:", loss.item())


loss.backward()

print("Backward pass successful!")
