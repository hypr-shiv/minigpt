
import math
from pathlib import Path

import torch

project_root = Path(__file__).resolve().parent.parent

if __package__ in (None, ""):
    import sys

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from model.gpt import GPTLanguageModel

device = "cuda" if torch.cuda.is_available() else "cpu"

checkpoint_path = project_root / "checkpoints" / "minigpt.pth"
if not checkpoint_path.exists():
    raise FileNotFoundError(
        "Trained model not found. Run training/train.py first."
    )

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=False
)

vocab_size = checkpoint["vocab_size"]
block_size = checkpoint["block_size"]
num_layers = checkpoint["num_layers"]

if "stoi" in checkpoint and "itos" in checkpoint:
    stoi = checkpoint["stoi"]
    itos = checkpoint["itos"]
else:
    from tokenizer.tokenizer import itos, stoi

if len(stoi) != vocab_size or len(itos) != vocab_size:
    raise ValueError("Checkpoint vocabulary does not match the tokenizer.")

model = GPTLanguageModel(
    vocab_size,
    num_layers
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()



def generate(
    prompt,
    max_new_tokens=200,
    temperature=1.0,
    top_k=10,
    top_p=None
):

    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("Temperature must be a finite number greater than zero.")

    if top_k is not None and (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or top_k <= 0
    ):
        raise ValueError("top_k must be a positive integer or None.")

    if top_p is not None and (
        isinstance(top_p, bool)
        or not isinstance(top_p, (int, float))
        or not math.isfinite(top_p)
        or not 0 < top_p <= 1
    ):
        raise ValueError("top_p must be a finite number in the range (0, 1].")

    try:
        encoded = [stoi[ch] for ch in prompt]
    except KeyError as e:
        raise ValueError(f"Unknown character: {e}")

    if not encoded:
        raise ValueError("Prompt cannot be empty.")

    input_ids = torch.tensor(
        [encoded],
        dtype=torch.long,
        device=device
    )

    
    with torch.no_grad():

        for _ in range(max_new_tokens):

            
            input_context = input_ids[:, -block_size:]

           
            logits, loss = model(input_context)

            
            logits = logits[:, -1, :]

            
            logits = logits / temperature

           
            if top_k is not None:

                k = min(top_k, logits.size(-1))

                values, indices = torch.topk(
                    logits,
                    k,
                    dim=-1
                )

                filtered_logits = torch.full_like(
                    logits,
                    float("-inf")
                )

                filtered_logits.scatter_(
                    1,
                    indices,
                    values
                )

                logits = filtered_logits

            if top_p is not None and top_p < 1:
                sorted_logits, sorted_indices = torch.sort(
                    logits,
                    descending=True,
                    dim=-1
                )
                cumulative_probabilities = torch.softmax(
                    sorted_logits,
                    dim=-1
                ).cumsum(dim=-1)
                sorted_indices_to_remove = cumulative_probabilities > top_p
                sorted_indices_to_remove[..., 1:] = (
                    sorted_indices_to_remove[..., :-1].clone()
                )
                sorted_indices_to_remove[..., 0] = False

                indices_to_remove = torch.zeros_like(
                    sorted_indices_to_remove
                ).scatter(
                    1,
                    sorted_indices,
                    sorted_indices_to_remove
                )
                logits = logits.masked_fill(indices_to_remove, float("-inf"))

            probabilities = torch.softmax(
                logits,
                dim=-1
            )

            
            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            
            input_ids = torch.cat(
                (input_ids, next_token),
                dim=1
            )

   
    output = "".join(
        [itos[idx.item()] for idx in input_ids[0]]
    )

    return output


if __name__ == "__main__":

    prompt = input("Enter your prompt: ")

    output = generate(
        prompt,
        max_new_tokens=200,
        temperature=0.7,
        top_k=None,
        top_p=0.9
    )

    print("\nGenerated Text:")
    print(output)
