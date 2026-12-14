
import torch
import torch.nn as nn

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from config import EMBEDDING_DIM, DROPOUT
from model.attention import CausalSelfAttention


class FeedForwardNetwork(nn.Module):

    def __init__(self):

        super().__init__()

        
        hidden_dim = EMBEDDING_DIM * 4

        self.network = nn.Sequential(

            
            nn.Linear(EMBEDDING_DIM, hidden_dim),

            
            nn.GELU(),

            
            nn.Linear(hidden_dim, EMBEDDING_DIM),

            
            nn.Dropout(DROPOUT)
        )

    def forward(self, x):

        return self.network(x)


class TransformerBlock(nn.Module):

    def __init__(self):

        super().__init__()

       
        self.ln1 = nn.LayerNorm(EMBEDDING_DIM)

        
        self.attention = CausalSelfAttention()

        
        self.ln2 = nn.LayerNorm(EMBEDDING_DIM)

       
        self.feed_forward = FeedForwardNetwork()

    def forward(self, x):

        
        normalized_x = self.ln1(x)

        
        attention_output = self.attention(normalized_x)

        
        x = x + attention_output

       
        normalized_x = self.ln2(x)

        
        ff_output = self.feed_forward(normalized_x)

        
        x = x + ff_output

        return x
