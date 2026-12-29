# Baseline Architecture and Experimental Plan

## 1. Task

Translate an English source sentence $x = (x_1, \dots, x_n)$ into an Urdu
target sentence $y = (y_1, \dots, y_m)$ using a sequence-to-sequence LSTM
model with attention. The baseline is trained from scratch on a parallel
corpus; no pretrained translation model is planned.

## 2. Data pipeline

- **Format:** UTF-8 TSV, one English-Urdu pair per line, no header.
- **Splits:** train / validation / test, disjoint at the sentence-pair level.
  The test set is held out until final evaluation.
- **Normalisation:** Unicode NFC, whitespace cleanup, and removal of empty
  pairs. English may be lowercased; Urdu must preserve its casing-free script
  and directionality.
- **Tokenisation (baseline):** word-level splitting on whitespace after
  punctuation-aware normalisation. Subword tokenisation is an optional later
  extension.
- **Vocabulary:** separate source and target vocabularies built from the
  training split only, with `<pad>`, `<unk>`, `<sos>`, and `<eos>` tokens.
  Rare tokens are mapped to `<unk>` using a minimum frequency threshold.
- **Batching:** length-sorted batches with dynamic padding and a padding mask
  so attention ignores `<pad>` positions.

## 3. Model

### Encoder

An embedding layer maps English token IDs to dense vectors. A bidirectional
or unidirectional LSTM produces hidden states $h_1, \dots, h_n$ and a final
encoder state that initialises the decoder. The baseline starts with a
single-layer unidirectional LSTM for CPU efficiency.

### Bahdanau (additive) attention

At decoder step $t$, with previous decoder state $s_{t-1}$:

$$
e_{t,i} = v_a^\top \tanh(W_a s_{t-1} + U_a h_i)
$$

$$
\alpha_{t,i} = \frac{\exp(e_{t,i})}{\sum_{j=1}^{n} \exp(e_{t,j})},
\qquad
c_t = \sum_{i=1}^{n} \alpha_{t,i} h_i
$$

Padding positions are masked before the softmax so they receive zero weight.

### Decoder

An embedding of the previous target token (or `<sos>` at the first step) is
combined with the previous hidden state and the attention context $c_t$ to
update the decoder LSTM state. A linear projection over the target vocabulary
produces next-token logits. During inference, greedy decoding is the baseline;
beam search is optional if time and CPU budget allow.

## 4. Training

- Loss: token-level cross-entropy, ignoring `<pad>` targets.
- Teacher forcing with a configurable ratio.
- Optimiser: Adam; gradient clipping to stabilise LSTM training.
- Model selection: best validation loss (and periodic BLEU checks).
- Checkpointing: save model weights, optimiser state, vocabulary metadata, and
  the configuration for reproducibility.

## 5. Evaluation

- Primary automatic metric: corpus-level BLEU using `sacrebleu`, reported on
  the held-out test set with the tokenisation setting documented.
- Secondary analysis: loss/BLEU learning curves, translation length statistics,
  attention heatmaps, and qualitative error categories (omissions, additions,
  reordering, morphology, named entities).
- Report mean and variance over at least two seeds if compute allows.

## 6. Planned package responsibilities

| Package/module | Responsibility |
|---|---|
| `en_ur_nmt.data` | TSV loading, normalisation, tokenisation, vocabularies, datasets, collation |
| `en_ur_nmt.models` | Encoder, attention, decoder, and combined Seq2Seq model |
| `en_ur_nmt.training` | Training loop, validation, optimisation, checkpointing |
| `en_ur_nmt.evaluation` | BLEU computation, decoding metrics, result export |
| `en_ur_nmt.inference` | Greedy/beam decoding and translation helpers |
| `en_ur_nmt.utils` | Seeding, device selection, configuration and logging helpers |

## 7. Open decisions

- Corpus source, licence, and citation to be selected and documented.
- Final tokenisation strategy (word-level baseline vs. subword).
- Whether to use a bidirectional encoder and how many LSTM layers fit the
  CPU/RAM budget.
- Final hyperparameters, chosen using validation performance only.
