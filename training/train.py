
import argparse
import csv
from pathlib import Path

import torch

project_root = Path(__file__).resolve().parent.parent

if __package__ in (None, ""):
    import sys

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from config import (
    BLOCK_SIZE,
    BATCH_SIZE,
    LEARNING_RATE,
    GRAD_CLIP_NORM
)

from tokenizer.tokenizer import encoded_dataset, vocab
from model.gpt import GPTLanguageModel




MAX_ITERS = 5000
EVAL_INTERVAL = 500
EVAL_ITERS = 100
SAVE_INTERVAL = EVAL_INTERVAL

parser = argparse.ArgumentParser(description="Train the mini GPT model.")
parser.add_argument(
    "--resume",
    action="store_true",
    help="Resume from the latest checkpoint in checkpoints/minigpt.pth."
)
args = parser.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Training device:", DEVICE)


data = torch.tensor(
    encoded_dataset,
    dtype=torch.long
)


split_index = int(0.9 * len(data))

train_data = data[:split_index]
validation_data = data[split_index:]

vocab_size = len(vocab)

print("Vocabulary size:", vocab_size)
print("Total tokens:", len(data))
print("Training tokens:", len(train_data))
print("Validation tokens:", len(validation_data))




if len(train_data) <= BLOCK_SIZE:
    raise ValueError("Training dataset is too small.")

if len(validation_data) <= BLOCK_SIZE:
    raise ValueError("Validation dataset is too small.")




def get_batch(split):

    source = train_data if split == "train" else validation_data

    start_indices = torch.randint(
        len(source) - BLOCK_SIZE,
        (BATCH_SIZE,)
    )

    x = torch.stack([
        source[i:i + BLOCK_SIZE]
        for i in start_indices
    ])

    y = torch.stack([
        source[i + 1:i + BLOCK_SIZE + 1]
        for i in start_indices
    ])

    return x.to(DEVICE), y.to(DEVICE)




model = GPTLanguageModel(
    vocab_size=vocab_size,
    num_layers=4
).to(DEVICE)

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print("Total model parameters:", total_parameters)




optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=MAX_ITERS
)

checkpoint_dir = project_root / "checkpoints"
checkpoint_path = checkpoint_dir / "minigpt.pth"
loss_history_path = project_root / "training" / "loss_history.csv"
loss_plot_path = project_root / "training" / "loss_history.png"
start_iteration = 0
loss_history = []

if args.resume:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            "Cannot resume: checkpoint not found at {}.".format(checkpoint_path)
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    loss_history = checkpoint.get("loss_history", [])
    if not isinstance(loss_history, list):
        raise ValueError("Checkpoint loss history must be a list.")

    training_state_keys = (
        "optimizer_state_dict",
        "scheduler_state_dict",
        "iteration"
    )
    has_training_state = [
        key in checkpoint
        for key in training_state_keys
    ]

    if all(has_training_state):
        start_iteration = checkpoint["iteration"]
        if (
            isinstance(start_iteration, bool)
            or not isinstance(start_iteration, int)
            or not 0 <= start_iteration <= MAX_ITERS
        ):
            raise ValueError("Checkpoint iteration is outside the training range.")

        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        print("Resuming training from step {}.".format(start_iteration))
    elif any(has_training_state):
        raise ValueError("Checkpoint contains incomplete training state.")
    else:
        print(
            "Checkpoint contains model weights only; "
            "resuming with a fresh optimizer from step 0."
        )


def save_checkpoint(completed_iterations):
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    temporary_path = checkpoint_path.with_suffix(".pth.tmp")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "iteration": completed_iterations,
            "loss_history": loss_history,
            "vocab_size": vocab_size,
            "block_size": BLOCK_SIZE,
            "num_layers": 4,
            "stoi": {ch: i for i, ch in enumerate(vocab)},
            "itos": {i: ch for i, ch in enumerate(vocab)}
        },
        temporary_path
    )
    temporary_path.replace(checkpoint_path)


def save_loss_history():
    with loss_history_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("iteration", "train_loss", "validation_loss")
        )
        writer.writeheader()
        writer.writerows(loss_history)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots()
    axis.plot(
        [entry["iteration"] for entry in loss_history],
        [entry["train_loss"] for entry in loss_history],
        label="Training loss"
    )
    axis.plot(
        [entry["iteration"] for entry in loss_history],
        [entry["validation_loss"] for entry in loss_history],
        label="Validation loss"
    )
    axis.set_xlabel("Training step")
    axis.set_ylabel("Loss")
    axis.legend()
    figure.savefig(loss_plot_path)
    plt.close(figure)



@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split in ["train", "validation"]:

        losses = torch.zeros(EVAL_ITERS)

        for k in range(EVAL_ITERS):

            x, y = get_batch(split)

            logits, loss = model(x, y)

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results




model.train()

for iteration in range(start_iteration, MAX_ITERS):

    
    if iteration % EVAL_INTERVAL == 0:

        losses = estimate_loss()
        loss_history.append({
            "iteration": iteration,
            "train_loss": losses["train"],
            "validation_loss": losses["validation"]
        })
        save_loss_history()

        print(
            f"Step: {iteration} | "
            f"Train Loss: {losses['train']:.4f} | "
            f"Validation Loss: {losses['validation']:.4f} | "
            f"Learning Rate: {optimizer.param_groups[0]['lr']:.6g}"
        )

  
    x, y = get_batch("train")

  
    logits, loss = model(x, y)

    
    optimizer.zero_grad(set_to_none=True)

   
    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        GRAD_CLIP_NORM
    )

    
    optimizer.step()
    scheduler.step()

    completed_iterations = iteration + 1
    if (
        completed_iterations % SAVE_INTERVAL == 0
        or completed_iterations == MAX_ITERS
    ):
        save_checkpoint(completed_iterations)
        print("Checkpoint saved at step {}.".format(completed_iterations))



print("\nTraining completed!")
print("Latest model and training state saved successfully.")
