import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


class TransformerBlock(nn.Module):
    """
    A standard Transformer block with multi-head self-attention and a feed-forward network.

    This implementation uses pre-layer normalization (Pre-LN) which has been shown to
    provide more stable training compared to the original post-LN architecture.
    """

    def __init__(
            self,
            embed_dim: int,
            num_heads: int,
            ff_dim: int,
            dropout: float = 0.1
    ):
        """
        Initialize transformer block with fixed dimensions.

        Args:
            embed_dim: Dimension of the input embeddings
            num_heads: Number of attention heads
            ff_dim: Dimension of the feed-forward network
            dropout: Dropout rate
        """
        super().__init__()

        # Adjust num_heads to ensure it divides embed_dim
        self.num_heads = self._find_compatible_heads(embed_dim, num_heads)
        self.embed_dim = embed_dim

        print(f"[INFO] Using {self.num_heads} transformer heads with embed dimension {embed_dim}")

        # Multi-head self-attention
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=self.num_heads,
            dropout=dropout,
            batch_first=True  # Expect batch dim first [batch, seq, features]
        )

        # Feed-forward network
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim)
        )

        # Layer normalizations (Pre-LN architecture)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        # Dropout for connections
        self.dropout = nn.Dropout(dropout)

    def _find_compatible_heads(self, embed_dim, requested_heads):
        """Find the largest number of heads <= requested_heads that divides embed_dim"""
        for heads in range(requested_heads, 0, -1):
            if embed_dim % heads == 0:
                return heads
        return 1  # Fallback to 1 head if no other divisor is found

    def forward(self, x, attention_mask: Optional[torch.Tensor] = None):
        """
        Forward pass through the transformer block without in-place operations.

        Args:
            x: Input tensor of shape [batch_size, seq_len, embed_dim]
            attention_mask: Optional mask for attention (e.g., for padding)

        Returns:
            output: Transformed tensor
        """
        # Pre-LN architecture (normalize then apply sublayer)

        # Self-attention sublayer
        residual = x
        x_norm = self.norm1(x)

        # MultiheadAttention expects [batch_size, seq_len, embed_dim]
        attn_output, _ = self.attention(
            query=x_norm,
            key=x_norm,
            value=x_norm,
            attn_mask=attention_mask,
            need_weights=False
        )

        # First residual connection (create new tensor, not in-place)
        x = residual + self.dropout(attn_output)

        # Feed-forward sublayer
        residual = x
        x_norm = self.norm2(x)
        ff_output = self.feed_forward(x_norm)

        # Second residual connection (create new tensor, not in-place)
        x = residual + self.dropout(ff_output)

        return x