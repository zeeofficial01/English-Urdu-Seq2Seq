"""LSTM encoder with packed sequences for variable-length English sources."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class Encoder(nn.Module):
    """Embedding + unidirectional LSTM encoder.

    Parameters
    ----------
    vocab_size:
        Size of the English source vocabulary (including reserved IDs).
    embedding_dim:
        Embedding dimension for source tokens.
    hidden_dim:
        LSTM hidden/cell state dimension.
    num_layers:
        Number of stacked LSTM layers.
    dropout:
        Dropout applied to embeddings and between LSTM layers (when >1 layer).
    pad_id:
        Padding token ID; its embedding is fixed to zero.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.1,
        pad_id: int = 0,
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
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(
        self,
        source_ids: torch.Tensor,
        source_lengths: torch.Tensor,
        source_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode a batch of padded source sequences.

        Args:
            source_ids: Long tensor ``[batch, max_source_len]`` with right padding.
            source_lengths: Long tensor ``[batch]`` of true source lengths.
            source_mask: Optional bool tensor ``[batch, max_source_len]`` where
                ``True`` marks a real token and ``False`` marks padding.

        Returns:
            outputs: Padded encoder outputs ``[batch, max_source_len, hidden_dim]``.
                Padded positions are explicitly zeroed.
            hidden: Final LSTM hidden state ``[num_layers, batch, hidden_dim]``.
            cell: Final LSTM cell state ``[num_layers, batch, hidden_dim]``.
        """
        if source_ids.dim() != 2:
            raise ValueError("source_ids must have shape [batch, source_len]")
        if source_lengths.dim() != 1 or source_lengths.size(0) != source_ids.size(0):
            raise ValueError("source_lengths must have shape [batch]")

        lengths_cpu = source_lengths.detach().to(device="cpu", dtype=torch.long)
        if torch.any(lengths_cpu <= 0):
            raise ValueError("Every source sequence must have length >= 1")
        if torch.any(lengths_cpu > source_ids.size(1)):
            raise ValueError("source_lengths cannot exceed padded source width")

        embedded = self.dropout(self.embedding(source_ids))
        packed = pack_padded_sequence(
            embedded,
            lengths_cpu,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_outputs, (hidden, cell) = self.lstm(packed)
        outputs, _ = pad_packed_sequence(
            packed_outputs,
            batch_first=True,
            total_length=source_ids.size(1),
        )

        if source_mask is not None:
            if source_mask.shape != source_ids.shape:
                raise ValueError("source_mask must match source_ids shape")
            valid = source_mask.to(dtype=outputs.dtype, device=outputs.device).unsqueeze(-1)
            outputs = outputs * valid

        return outputs, hidden, cell
