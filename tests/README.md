# Tests

Tests will be added alongside the implementation. Run them from the project
root with:

```bash
pytest
```

Planned coverage:

- Text normalisation/tokenisation and TSV loading.
- Vocabulary special tokens and numericalisation.
- Tensor shapes and masking for the encoder, Bahdanau attention, and decoder.
- Overfit test on a tiny synthetic batch as a sanity check for the training
  loop.
- Checkpoint save/load and greedy decoding smoke test.
- BLEU wrapper and evaluation output format.
