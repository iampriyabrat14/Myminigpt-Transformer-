# 02 — Architecture Deep Dive

---

## 1. Full Transformer Architecture (Original Paper)

The original Transformer (*Attention Is All You Need*, 2017) is an **Encoder-Decoder** model designed for sequence-to-sequence tasks (e.g., translation).

```
Input Sequence                    Output Sequence
     │                                  │
     ▼                                  ▼
[Embedding + PE]              [Embedding + PE]
     │                                  │
┌────▼────────────┐           ┌─────────▼────────┐
│   ENCODER       │           │    DECODER        │
│                 │           │                   │
│ ┌─────────────┐ │           │ ┌───────────────┐ │
│ │ Multi-Head  │ │           │ │ Masked MH     │ │
│ │ Self-Attn   │ │           │ │ Self-Attn     │ │
│ └──── + LN ───┘ │           │ └──── + LN ────┘ │
│ ┌─────────────┐ │   Memory  │ ┌───────────────┐ │
│ │   FFN       │ │──────────►│ │ Cross-Attn    │ │
│ └──── + LN ───┘ │           │ └──── + LN ────┘ │
│   × N layers    │           │ ┌───────────────┐ │
└─────────────────┘           │ │   FFN         │ │
                              │ └──── + LN ────┘ │
                              │   × N layers      │
                              └───────────────────┘
                                       │
                              [Linear + Softmax]
                                       │
                                  Next Token
```

---

## 2. Encoder Block

Each encoder layer has **two sub-layers**:

### Sub-layer 1: Multi-Head Self-Attention
- Every token attends to every other token (bidirectional)
- Captures relationships in both directions
- No masking — all tokens visible

### Sub-layer 2: Feed-Forward Network
- Applied independently to each token position
- Same weights for all positions (position-wise FFN)

**Residual + LayerNorm wraps each sub-layer:**
```
x = LayerNorm(x + MultiHeadSelfAttention(x))
x = LayerNorm(x + FFN(x))
```

**Output**: Contextual representation of the input sequence (encoder memory).

---

## 3. Decoder Block

Each decoder layer has **three sub-layers**:

### Sub-layer 1: Masked Multi-Head Self-Attention
- Tokens can only attend to **previous** tokens (causal masking)
- Prevents "cheating" — the model can't see the future during training

### Sub-layer 2: Cross-Attention (Encoder-Decoder Attention)
- Queries come from the **decoder**
- Keys and Values come from the **encoder output**
- Allows decoder to focus on relevant parts of the input sequence

### Sub-layer 3: Feed-Forward Network
- Same as encoder FFN

---

## 4. Model Variants: GPT vs BERT vs T5

| Feature | GPT (Decoder-only) | BERT (Encoder-only) | T5 (Encoder-Decoder) |
|---------|-------------------|---------------------|----------------------|
| Architecture | Decoder stack | Encoder stack | Full Encoder-Decoder |
| Attention | Causal (left-to-right) | Bidirectional | Both |
| Training objective | Next-token prediction (CLM) | Masked LM + NSP | Text-to-text (MLM) |
| Best for | Text generation, chat | Classification, NER, QA | Translation, summarization |
| Context | Past tokens only | All tokens | Both |
| Examples | GPT-2/3/4, LLaMA | BERT, RoBERTa, DistilBERT | T5, FLAN-T5, UL2 |

### GPT (Generative Pre-trained Transformer)
- **Decoder-only** — only the causal masked self-attention stack
- Trained on next-token prediction (autoregressive)
- Great for: text generation, code generation, chat

### BERT (Bidirectional Encoder Representations from Transformers)
- **Encoder-only** — sees all tokens bidirectionally
- Trained on Masked LM (predict masked tokens) + Next Sentence Prediction
- Great for: understanding tasks — sentiment, NER, question answering

### T5 (Text-to-Text Transfer Transformer)
- **Full encoder-decoder**
- Frames every NLP task as text-to-text
- `"translate English to French: Hello"` → `"Bonjour"`

---

## 5. GPT-2 Architecture (Decoder-Only, Detailed)

```
Input Text
    │
    ▼
[Tokenizer — BPE, vocab=50,257]
    │
    ▼
[Token Embedding (50,257 × 768)]
    +
[Positional Embedding (1024 × 768)]
    │
    ▼
┌─────────────────────────────┐
│      Transformer Block ×12  │
│  ┌──────────────────────┐   │
│  │  LayerNorm           │   │
│  │  Masked MH Attention │   │
│  │  + Residual          │   │
│  └──────────────────────┘   │
│  ┌──────────────────────┐   │
│  │  LayerNorm           │   │
│  │  Feed-Forward (MLP)  │   │
│  │  + Residual          │   │
│  └──────────────────────┘   │
└─────────────────────────────┘
    │
    ▼
[Final LayerNorm]
    │
    ▼
[Linear (768 → 50,257)] — weight tied to token embedding
    │
    ▼
[Softmax → Probability distribution]
    │
    ▼
[Sample next token]
```

**GPT-2 Small Dimensions**:
- d_model = 768
- n_heads = 12
- d_head = 64  (768 / 12)
- n_layers = 12
- d_ff = 3,072  (4 × d_model)
- max_seq_len = 1,024
- vocab_size = 50,257

---

## 6. How Causal Masking Works

During training, the decoder processes all positions in parallel but must not see future tokens.

**Masking strategy**: Set attention scores for future positions to `-inf` before softmax (they become 0 probability).

```
Attention mask for sequence length 4:
Position:  0    1    2    3
   0    [ 0   -inf -inf -inf ]
   1    [ 0    0   -inf -inf ]
   2    [ 0    0    0   -inf ]
   3    [ 0    0    0    0   ]
```

Token at position 2 can attend to positions 0, 1, 2 — but NOT 3.

---

## 7. Weight Tying

In GPT models, the **output linear layer** shares weights with the **input token embedding matrix**:

- Input embedding: maps token ID → vector (vocab_size × d_model)
- Output linear: maps vector → logit per token (d_model × vocab_size)

Both use the **same matrix** (transposed). Benefits:
- Reduces parameters by ~38M for GPT-2
- Regularizes the model — tokens similar in embedding space get similar output scores

---

## 8. Scaling Laws (Chinchilla)

Transformers follow predictable **power-law scaling**:

| What You Scale | Effect |
|---------------|--------|
| Model size (N) | Better performance |
| Data size (D) | Better performance |
| Compute (C ≈ 6ND) | Better performance |

**Chinchilla rule** (2022): For a given compute budget, train a model with ~20 tokens per parameter.
- GPT-3 (175B params) should train on ~3.5T tokens for optimal efficiency
- LLaMA follows this: smaller models, more tokens → competitive with larger models

---

## 9. Key Architectural Innovations (Post-2017)

| Innovation | Model | What It Does |
|-----------|-------|-------------|
| Rotary Position Embedding (RoPE) | LLaMA, GPT-NeoX | Encodes position in attention weights; better extrapolation |
| ALiBi | BLOOM | Additive bias to attention scores based on distance |
| Flash Attention | Many modern models | Memory-efficient exact attention via kernel fusion |
| Grouped Query Attention (GQA) | LLaMA-2/3 | Multiple query heads share fewer K/V heads → less memory |
| Multi-Query Attention (MQA) | PaLM | Single K/V head shared by all queries → fastest inference |
| SwiGLU activation | LLaMA | Replaces GELU in FFN; better performance |
| RMS Norm | LLaMA | Simpler than LayerNorm; no mean subtraction |

---

## 10. Context Window & KV Cache

### Context Window
Maximum number of tokens the model can process at once. Beyond this, the model has no memory.
- GPT-2: 1,024 | GPT-4: 128k | Claude: 200k

### KV Cache
During **inference** (autoregressive generation):
- Recalculate Key and Value matrices every step = extremely slow
- **KV Cache**: Store K/V for all previous tokens, only compute for new token
- Trades memory for speed — essential for production LLM serving

```
Without KV Cache: O(n²) compute per token
With KV Cache:    O(n) compute per token
```
