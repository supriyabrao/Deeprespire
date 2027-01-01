"""
============================================================
Multi-Head Self Attention
DLBEA V2

Author : Supriya Rao
============================================================
"""

import torch
import torch.nn as nn


class MultiHeadAttentionBlock(nn.Module):

    def __init__(
        self,
        embed_dim=256,
        num_heads=4,
        dropout=0.2
    ):

        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm = nn.LayerNorm(embed_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        attention_output, attention_weights = self.attention(
            x,
            x,
            x
        )

        x = self.norm(
            x + self.dropout(attention_output)
        )

        return x, attention_weights