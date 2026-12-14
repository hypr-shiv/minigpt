# MiniGPT – GPT Language Model From Scratch

<p align="center">
  <b>A Beginner-Friendly Generative AI Project</b>
</p>

## Overview

MiniGPT is a small-scale GPT-based language model developed from scratch using Python and Deep Learning. The project demonstrates how Generative Pre-trained Transformers (GPT) work internally using Transformer architecture, self-attention mechanisms, embeddings, and character-level tokenization.

The model is trained on Shakespeare's text dataset to learn language patterns and generate new text based on user-provided prompts.

## Features

- Character-level Tokenization
- Token and Positional Embeddings
- Self-Attention Mechanism
- Transformer Architecture
- Feed-Forward Neural Networks
- Training and Validation Loss Monitoring
- Model Checkpoint Saving
- Text Generation
- Temperature Sampling
- Top-K and Top-P Sampling

## Technologies Used

- Python
- PyTorch
- NumPy
- Deep Learning
- Transformer Architecture
- Natural Language Processing (NLP)

## Project Structure

```text
MiniGPT/
│
├── dataset/
│   └── input.txt
│
├── tokenizer/
│   └── tokenizer.py
│
├── model/
│   ├── embedding.py
│   ├── attention.py
│   ├── transformer.py
│   └── gpt.py
│
├── checkpoints/
│   └── minigpt.pth
│
├── train.py
├── generate.py
├── config.py
├── requirements.txt
└── README.md
```

*Note: The structure above represents the intended project organization. Adjust it to match your actual repository.*

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/hypr-shiv/minigpt.git
```

**2. Navigate to the project**

```bash
cd MiniGPT
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

## Dataset

MiniGPT uses a Shakespeare text dataset for training.

The dataset helps the model learn:
- Character sequences
- Language patterns
- Sentence structures
- Dialogue styles

## Model Training

Run the training script:

```bash
python train.py
```

The model trains using next-character prediction and saves checkpoints during training.

## Text Generation

After training, generate text using:

```bash
python generate.py
```

Provide a starting prompt to generate Shakespeare-style text.

## Training Results

| Metric | Result |
|---|---:|
| Training Steps | 5,000 |
| Final Reported Training Loss | 1.4460 |
| Final Reported Validation Loss | 1.6264 |
| Approx. Validation Perplexity | 5.09 |

*Loss values are from the reported step 4500.*

## Future Improvements

- Develop a conversational chatbot interface.
- Implement instruction fine-tuning.
- Improve tokenizer using Byte Pair Encoding (BPE).
- Support multi-turn conversations.
- Improve text generation quality.
- Experiment with larger datasets and model architectures.

## Learning Objectives

This project aims to provide practical knowledge of:

- How GPT models work.
- How Transformer architecture processes text.
- How self-attention works.
- How language models are trained.
- How next-token prediction generates text.
- How sampling techniques influence text generation.

## Author

**Shivam Yadav**

AI and Machine Learning Enthusiast

## License

This project is intended for educational and learning purposes.
