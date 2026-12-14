
import torch
import torch.nn as nn

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from config import EMBEDDING_DIM, BLOCK_SIZE, NUM_HEADS, DROPOUT


class CausalSelfAttention(nn.Module):

    def __init__(self):

        super().__init__()

        
        self.embedding_dim = EMBEDDING_DIM
        self.num_heads = NUM_HEADS

        #
        assert self.embedding_dim % self.num_heads == 0

        self.head_dim = self.embedding_dim // self.num_heads

        
        self.query = nn.Linear(self.embedding_dim, self.embedding_dim)
        self.key = nn.Linear(self.embedding_dim, self.embedding_dim)
        self.value = nn.Linear(self.embedding_dim, self.embedding_dim)

        
        self.output_projection = nn.Linear(
            self.embedding_dim,
            self.embedding_dim
        )

       
        self.attention_dropout = nn.Dropout(DROPOUT)
        self.residual_dropout = nn.Dropout(DROPOUT)

        # Causal mask: tokens cannot see future tokens
        mask = torch.tril(
            torch.ones(BLOCK_SIZE, BLOCK_SIZE, dtype=torch.bool)
        )

        self.register_buffer("causal_mask", mask)

    def forward(self, x):

        
        batch_size, sequence_length, channels = x.shape

        if sequence_length > BLOCK_SIZE:
            raise ValueError("Sequence length exceeds BLOCK_SIZE")

        # Generate Query, Key and Value
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Split embedding dimensions into multiple heads
        Q = Q.view(
            batch_size, sequence_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        K = K.view(
            batch_size, sequence_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        V = V.view(
            batch_size, sequence_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        # Calculate attention scores
        scores = Q @ K.transpose(-2, -1)

        # Scale attention scores
        scores = scores / (self.head_dim ** 0.5)

        # Apply causal mask
        mask = self.causal_mask[:sequence_length, :sequence_length]

        scores = scores.masked_fill(
            ~mask,
            float("-inf")
        )

        # Convert scores into probabilities
        attention_weights = torch.softmax(scores, dim=-1)

        attention_weights = self.attention_dropout(
            attention_weights
        )

      
        output = attention_weights @ V

        # Combine attention heads
        output = output.transpose(1, 2).contiguous().view(
            batch_size,
            sequence_length,
            self.embedding_dim
        )

        
        output = self.output_projection(output)

        output = self.residual_dropout(output)

        return output
