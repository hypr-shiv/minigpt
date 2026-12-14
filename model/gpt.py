
import torch
import torch.nn as nn

from config import (
    EMBEDDING_DIM,
    BLOCK_SIZE,
    DROPOUT
)

from model.embedding import TokenAndPositionEmbedding
from model.transformer import TransformerBlock


class GPTLanguageModel(nn.Module):

    def __init__(self, vocab_size, num_layers=4):

        super().__init__()

        # 1. Token and Position Embedding
        self.embedding = TokenAndPositionEmbedding(vocab_size)

        # 2. Dropout
        self.dropout = nn.Dropout(DROPOUT)

        # 3. Stack Transformer Blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock()
            for _ in range(num_layers)
        ])

        # 4. Final Layer Normalization
        self.final_layer_norm = nn.LayerNorm(EMBEDDING_DIM)

        # 5. Language Model Head
        self.language_model_head = nn.Linear(
            EMBEDDING_DIM,
            vocab_size
        )

        self.block_size = BLOCK_SIZE

    def forward(self, input_ids, targets=None):

        batch_size, sequence_length = input_ids.shape

        # Check sequence length
        if sequence_length > self.block_size:
            raise ValueError(
                "Sequence length exceeds BLOCK_SIZE"
            )

        # Step 1: Generate embeddings
        x = self.embedding(input_ids)

        # Step 2: Apply dropout
        x = self.dropout(x)

        # Step 3: Pass through Transformer Blocks
        for block in self.transformer_blocks:
            x = block(x)

        # Step 4: Final normalization
        x = self.final_layer_norm(x)

        # Step 5: Generate logits
        logits = self.language_model_head(x)

        loss = None

        # Step 6: Calculate loss during training
        if targets is not None:

            logits_for_loss = logits.reshape(
                batch_size * sequence_length,
                -1
            )

            targets = targets.reshape(
                batch_size * sequence_length
            )

            loss_function = nn.CrossEntropyLoss()

            loss = loss_function(
                logits_for_loss,
                targets
            )

        return logits, loss
