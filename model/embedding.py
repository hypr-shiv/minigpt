

import torch
import torch.nn as nn

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from config import EMBEDDING_DIM, BLOCK_SIZE


class TokenAndPositionEmbedding(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        
        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=EMBEDDING_DIM
        )

       
        self.position_embedding = nn.Embedding(
            num_embeddings=BLOCK_SIZE,
            embedding_dim=EMBEDDING_DIM
        )

    def forward(self, x):

        
        batch_size, sequence_length = x.shape

       
        token_vectors = self.token_embedding(x)

       
        positions = torch.arange(
            sequence_length,
            device=x.device
        )

        
        position_vectors = self.position_embedding(positions)

        
        embeddings = token_vectors + position_vectors

        return embeddings



if __name__ == "__main__":

    vocab_size = 65

    embedding = TokenAndPositionEmbedding(vocab_size)

   
    x = torch.randint(
        low=0,
        high=vocab_size,
        size=(32, 64)
    )

    output = embedding(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
    print("Embedding layer is working!")
