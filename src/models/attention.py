"""Bahdanau (additive) attention with padding masks."""

from __future__ import annotations

import torch
from torch import nn


class BahdanauAttention(nn.Module):
    """Additive attention over encoder outputs.

    Score:
        ``e_{t,i} = v_a^T tanh(W_a s_{t-1} + U_a h_i)``

    Padded encoder positions are masked before softmax so they receive exactly
    zero attention weight.
    """

    def __init__(
        self,
        encoder_hidden_dim: int,
        decoder_hidden_dim: int,
        attention_dim: int | None = None,
    ) -> None:
        super().__init__()
        if encoder_hidden_dim <= 0 or decoder_hidden_dim <= 0:
            raise ValueError("hidden dimensions must be positive")
        if attention_dim is None:
            attention_dim = decoder_hidden_dim
        if attention_dim <= 0:
            raise ValueError("attention_dim must be positive")

        self.encoder_hidden_dim = encoder_hidden_dim
        self.decoder_hidden_dim = decoder_hidden_dim
        self.attention_dim = attention_dim

        self.W_decoder = nn.Linear(decoder_hidden_dim, attention_dim, bias=False)
        self.U_encoder = nn.Linear(encoder_hidden_dim, attention_dim, bias=False)
        self.v = nn.Linear(attention_dim, 1, bias=False)

    def forward(
        self,
        decoder_hidden: torch.Tensor,
        encoder_outputs: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute context vector and attention weights.

        Args:
            decoder_hidden: Previous decoder top-layer hidden state ``[batch, decoder_hidden_dim]``.
            encoder_outputs: Encoder states ``[batch, source_len, encoder_hidden_dim]``.
            mask: Optional bool tensor ``[batch, source_len]`` where ``True``
                marks valid encoder positions and ``False`` marks padding.

        Returns:
            context: Weighted encoder summary ``[batch, encoder_hidden_dim]``.
            weights: Attention distribution ``[batch, source_len]``. Valid
                positions sum to 1; padded positions are exactly 0.
        """
        if decoder_hidden.dim() != 2:
            raise ValueError("decoder_hidden must have shape [batch, hidden_dim]")
        if encoder_outputs.dim() != 3:
            raise ValueError("encoder_outputs must have shape [batch, source_len, hidden_dim]")
        if decoder_hidden.size(0) != encoder_outputs.size(0):
            raise ValueError("Batch size mismatch between decoder state and encoder outputs")

        # [batch, 1, attn_dim] + [batch, source_len, attn_dim] -> [batch, source_len, attn_dim]
        query = self.W_decoder(decoder_hidden).unsqueeze(1)
        keys = self.U_encoder(encoder_outputs)
        energy = torch.tanh(query + keys)
        scores = self.v(energy).squeeze(-1)  # [batch, source_len]

        valid_mask: torch.Tensor | None = None
        if mask is not None:
            if mask.shape != scores.shape:
                raise ValueError("mask must have shape [batch, source_len]")
            valid_mask = mask.to(dtype=torch.bool, device=scores.device)
            if not bool(valid_mask.any(dim=1).all()):
                raise ValueError("Every batch item must have at least one valid source position")
            scores = scores.masked_fill(~valid_mask, float("-inf"))

        weights = torch.softmax(scores, dim=1)

        if valid_mask is not None:
            # Explicitly enforce exact zeros at padded positions.
            weights = weights * valid_mask.to(dtype=weights.dtype)

        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights
