"""Complete English-to-Urdu Seq2Seq model with Bahdanau attention."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .decoder import Decoder
from .encoder import Encoder


def shift_target_sequences(
    target_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split full ``[<SOS>, ..., <EOS>, maybe <PAD>]`` targets into decoder inputs and gold outputs.

    Args:
        target_ids: Full padded target IDs ``[batch, target_len]`` including
            leading ``<SOS>`` and trailing ``<EOS>`` (and right padding if batched).

    Returns:
        decoder_input_ids: ``target_ids[:, :-1]`` (starts with ``<SOS>``).
        gold_target_ids: ``target_ids[:, 1:]`` (ends with ``<EOS>`` and padding).
    """
    if target_ids.dim() != 2 or target_ids.size(1) < 2:
        raise ValueError("target_ids must have shape [batch, target_len] with target_len >= 2")
    return target_ids[:, :-1], target_ids[:, 1:]


def cross_entropy_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    pad_id: int = 0,
) -> torch.Tensor:
    """Cross-entropy loss over all non-padding target positions.

    Args:
        logits: Raw model logits ``[batch, steps, target_vocab_size]`` where
            ``steps == target_ids.size(1) - 1``.
        target_ids: Full target IDs ``[batch, steps + 1]`` starting with
            ``<SOS>``; positions equal to ``pad_id`` after shifting are ignored.
        pad_id: Padding token ID ignored by the loss.

    Returns:
        Scalar mean cross-entropy loss.
    """
    if logits.dim() != 3:
        raise ValueError("logits must have shape [batch, steps, vocab_size]")
    _, gold_target_ids = shift_target_sequences(target_ids)
    if logits.size(0) != gold_target_ids.size(0) or logits.size(1) != gold_target_ids.size(1):
        raise ValueError("logits and shifted target_ids shapes do not align")

    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        gold_target_ids.reshape(-1),
        ignore_index=pad_id,
    )


class Seq2Seq(nn.Module):
    """Encoder -> Bahdanau attention -> Decoder sequence-to-sequence model."""

    def __init__(
        self,
        source_vocab_size: int,
        target_vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.1,
        attention_dim: int | None = None,
        pad_id: int = 0,
        unk_id: int = 1,
        sos_id: int = 2,
        eos_id: int = 3,
        teacher_forcing_ratio: float = 0.5,
    ) -> None:
        super().__init__()
        if not 0.0 <= teacher_forcing_ratio <= 1.0:
            raise ValueError("teacher_forcing_ratio must be in [0, 1]")

        self.source_vocab_size = source_vocab_size
        self.target_vocab_size = target_vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.pad_id = pad_id
        self.unk_id = unk_id
        self.sos_id = sos_id
        self.eos_id = eos_id
        self.teacher_forcing_ratio = teacher_forcing_ratio

        self.encoder = Encoder(
            vocab_size=source_vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_id=pad_id,
        )
        self.decoder = Decoder(
            vocab_size=target_vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_id=pad_id,
            attention_dim=attention_dim,
        )

    def encode(
        self,
        source_ids: torch.Tensor,
        source_lengths: torch.Tensor,
        source_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the encoder and return outputs, hidden state, and cell state."""
        return self.encoder(source_ids, source_lengths, source_mask)

    def decode_step(
        self,
        input_token_ids: torch.Tensor,
        hidden: torch.Tensor,
        cell: torch.Tensor,
        encoder_outputs: torch.Tensor,
        source_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one decoder step (shared by training and future inference)."""
        return self.decoder.forward_step(
            input_token_ids, hidden, cell, encoder_outputs, source_mask
        )

    def forward(
        self,
        source_ids: torch.Tensor,
        source_lengths: torch.Tensor,
        target_ids: torch.Tensor,
        source_mask: torch.Tensor | None = None,
        teacher_forcing_ratio: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute logits for all teacher-forced/autoregressive target steps.

        Args:
            source_ids: Padded English IDs ``[batch, max_source_len]``.
            source_lengths: True English lengths ``[batch]``.
            target_ids: Full Urdu target IDs ``[batch, max_target_len]`` including
                leading ``<SOS>`` and trailing ``<EOS>`` (plus right padding).
            source_mask: Optional bool padding mask ``[batch, max_source_len]``.
            teacher_forcing_ratio: Optional override in [0, 1]. When ``None``,
                uses 1.0 in eval mode and ``self.teacher_forcing_ratio`` in
                training mode. At 1.0 every step uses the gold previous token;
                at 0.0 every step uses the model's previous argmax prediction.

        Returns:
            logits: Raw vocabulary logits ``[batch, max_target_len - 1, target_vocab_size]``.
            attention_weights: ``[batch, max_target_len - 1, max_source_len]``.
        """
        if teacher_forcing_ratio is not None and not 0.0 <= teacher_forcing_ratio <= 1.0:
            raise ValueError("teacher_forcing_ratio must be in [0, 1]")

        encoder_outputs, hidden, cell = self.encode(
            source_ids, source_lengths, source_mask
        )
        decoder_input_ids, _ = shift_target_sequences(target_ids)
        steps = decoder_input_ids.size(1)

        if teacher_forcing_ratio is None:
            ratio = self.teacher_forcing_ratio if self.training else 1.0
        else:
            ratio = teacher_forcing_ratio

        if ratio >= 1.0:
            use_teacher_forcing = True
        elif ratio <= 0.0:
            use_teacher_forcing = False
        else:
            use_teacher_forcing = bool(torch.rand(1).item() < ratio)

        input_step = target_ids[:, 0]  # <SOS>
        logits_steps: list[torch.Tensor] = []
        attention_steps: list[torch.Tensor] = []

        for step in range(steps):
            logits, hidden, cell, _, attention_weights = self.decode_step(
                input_step,
                hidden,
                cell,
                encoder_outputs,
                source_mask,
            )
            logits_steps.append(logits)
            attention_steps.append(attention_weights)

            if step + 1 < steps:
                if use_teacher_forcing:
                    input_step = decoder_input_ids[:, step + 1]
                else:
                    input_step = logits.argmax(dim=-1)

        return (
            torch.stack(logits_steps, dim=1),
            torch.stack(attention_steps, dim=1),
        )

    @torch.no_grad()
    def greedy_decode(
        self,
        source_ids: torch.Tensor,
        source_lengths: torch.Tensor,
        source_mask: torch.Tensor | None = None,
        max_steps: int = 60,
        bos_id: int | None = None,
        eos_id: int | None = None,
    ) -> torch.Tensor:
        """Greedy inference helper (ready for later evaluation/inference phases).

        The caller should put the model in ``eval()`` mode before invoking this
        helper. Returns generated token IDs ``[batch, generated_steps]`` without
        a leading ``<SOS>``. Generation stops early once every sequence emits
        ``<EOS>`` or after ``max_steps``.
        """
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        start_id = self.sos_id if bos_id is None else bos_id
        end_id = self.eos_id if eos_id is None else eos_id

        encoder_outputs, hidden, cell = self.encode(
            source_ids, source_lengths, source_mask
        )
        batch_size = source_ids.size(0)
        device = source_ids.device
        input_ids = torch.full((batch_size,), start_id, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        generated: list[torch.Tensor] = []

        for _ in range(max_steps):
            logits, hidden, cell, _, _ = self.decode_step(
                input_ids, hidden, cell, encoder_outputs, source_mask
            )
            next_ids = logits.argmax(dim=-1)
            generated.append(next_ids)
            input_ids = next_ids
            finished = finished | next_ids.eq(end_id)
            if bool(finished.all()):
                break

        return torch.stack(generated, dim=1)
