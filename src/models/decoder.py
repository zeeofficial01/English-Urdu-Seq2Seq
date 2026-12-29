"""Attention-based LSTM decoder for Urdu target sequences."""

from __future__ import annotations

import torch
from torch import nn

from .attention import BahdanauAttention


class Decoder(nn.Module):
    """LSTM decoder with Bahdanau attention and a vocabulary projection.

    At each decoding step:
        1. Embed the previous Urdu token.
        2. Compute attention context from the previous decoder hidden state.
        3. Feed ``[embedding; context]`` into the decoder LSTM.
        4. Project ``[new_hidden; context]`` to target-vocabulary logits.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.1,
        pad_id: int = 0,
        attention_dim: int | None = None,
    ) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if embedding_dim <= 0 or hidden_dim <= 0 or num_layers <= 0:
            raise ValueError("embedding_dim, hidden_dim, and num_layers must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pad_id = pad_id

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.attention = BahdanauAttention(
            encoder_hidden_dim=hidden_dim,
            decoder_hidden_dim=hidden_dim,
            attention_dim=attention_dim,
        )
        self.lstm = nn.LSTM(
            input_size=embedding_dim + hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output_layer = nn.Linear(hidden_dim * 2, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward_step(
        self,
        input_token_ids: torch.Tensor,
        hidden: torch.Tensor,
        cell: torch.Tensor,
        encoder_outputs: torch.Tensor,
        source_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one decoder step.

        Args:
            input_token_ids: Previous target token IDs ``[batch]``.
            hidden: Decoder hidden state ``[num_layers, batch, hidden_dim]``.
            cell: Decoder cell state ``[num_layers, batch, hidden_dim]``.
            encoder_outputs: Encoder outputs ``[batch, source_len, hidden_dim]``.
            source_mask: Optional bool mask ``[batch, source_len]`` (True=valid).

        Returns:
            logits: Unnormalized target-vocabulary logits ``[batch, vocab_size]``.
            new_hidden: Updated hidden state ``[num_layers, batch, hidden_dim]``.
            new_cell: Updated cell state ``[num_layers, batch, hidden_dim]``.
            context: Attention context vector ``[batch, hidden_dim]``.
            attention_weights: Attention weights ``[batch, source_len]``.
        """
        if input_token_ids.dim() != 1:
            raise ValueError("input_token_ids must have shape [batch]")

        embedded = self.dropout(self.embedding(input_token_ids))  # [batch, emb]
        query = hidden[-1]  # top decoder layer: [batch, hidden]
        context, attention_weights = self.attention(
            query, encoder_outputs, mask=source_mask
        )

        lstm_input = torch.cat([embedded, context], dim=-1).unsqueeze(1)
        lstm_output, (new_hidden, new_cell) = self.lstm(lstm_input, (hidden, cell))
        step_output = lstm_output.squeeze(1)

        combined = torch.cat([step_output, context], dim=-1)
        logits = self.output_layer(self.dropout(combined))
        return logits, new_hidden, new_cell, context, attention_weights

    def forward(
        self,
        decoder_input_ids: torch.Tensor,
        encoder_outputs: torch.Tensor,
        source_mask: torch.Tensor | None,
        hidden: torch.Tensor,
        cell: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unroll the decoder over a full sequence of teacher-forced inputs.

        Args:
            decoder_input_ids: ``[batch, steps]`` target inputs (starting with ``<SOS>``).
            encoder_outputs: ``[batch, source_len, hidden_dim]``.
            source_mask: Optional bool mask ``[batch, source_len]``.
            hidden: Initial decoder hidden state ``[num_layers, batch, hidden_dim]``.
            cell: Initial decoder cell state ``[num_layers, batch, hidden_dim]``.

        Returns:
            logits: ``[batch, steps, target_vocab_size]`` raw logits.
            hidden: Final decoder hidden state.
            cell: Final decoder cell state.
            attention_weights: ``[batch, steps, source_len]`` attention weights.
        """
        if decoder_input_ids.dim() != 2:
            raise ValueError("decoder_input_ids must have shape [batch, steps]")
        steps = decoder_input_ids.size(1)
        if steps == 0:
            raise ValueError("decoder_input_ids must contain at least one step")

        logits_steps: list[torch.Tensor] = []
        attention_steps: list[torch.Tensor] = []
        for step in range(steps):
            logits, hidden, cell, _, attention_weights = self.forward_step(
                decoder_input_ids[:, step],
                hidden,
                cell,
                encoder_outputs,
                source_mask,
            )
            logits_steps.append(logits)
            attention_steps.append(attention_weights)

        return (
            torch.stack(logits_steps, dim=1),
            hidden,
            cell,
            torch.stack(attention_steps, dim=1),
        )
