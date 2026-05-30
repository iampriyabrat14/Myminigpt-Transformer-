# Transformer Learning Hub

Interview preparation resource for Transformer architecture — from fundamentals to production-level knowledge.

**Visual Reference**: [Transformer Explainer (Interactive)](https://poloclub.github.io/transformer-explainer/)

---

## Folder Structure

```
Transformer Learning/
├── README.md                    ← You are here
├── 01_Core_Concepts.md          ← Start here: tokens, embeddings, attention basics
├── 02_Architecture_Deep_Dive.md ← Encoder, Decoder, GPT vs BERT vs T5
├── 03_Attention_Mechanism.md    ← Self-attention, multi-head, cross-attention (math included)
├── 04_Interview_QA.md           ← 60+ real interview questions with answers
└── Code Examples/
    ├── attention.py             ← Scaled dot-product + multi-head attention from scratch
    └── transformer.py          ← Encoder-decoder transformer block in PyTorch
```

---

## Study Path

| Level | Files | Goal |
|-------|-------|------|
| Beginner | `01_Core_Concepts.md` | Understand what transformers do and why |
| Intermediate | `02_Architecture_Deep_Dive.md` + `03_Attention_Mechanism.md` | Explain the architecture end-to-end |
| Advanced | `Code Examples/` + `04_Interview_QA.md` | Implement from scratch, answer hard questions |

---

## Quick Cheat Sheet

| Concept | One-line Answer |
|---------|----------------|
| What is a Transformer? | A neural network that uses self-attention instead of RNNs to process sequences in parallel |
| Why attention? | Captures long-range dependencies in O(1) steps vs O(n) for RNNs |
| Q, K, V | Query, Key, Value — the three projections used to compute attention scores |
| Multi-head attention | Run attention `h` times in parallel to capture different relationship types |
| Positional encoding | Injects token order info since attention is permutation-invariant |
| Layer norm | Normalizes activations per token to stabilize training |
| Residual connection | Adds input to output of each sub-layer; prevents vanishing gradients |
| GPT vs BERT | GPT = decoder-only (generative); BERT = encoder-only (understanding) |
| Temperature | Controls randomness of token sampling; >1 = creative, <1 = deterministic |

---

## Key Numbers to Remember (GPT-2 Small)

- Parameters: **124 million**
- Layers (Transformer blocks): **12**
- Attention heads per layer: **12**
- Embedding dimension (d_model): **768**
- Feed-forward hidden dimension: **3,072** (4× d_model)
- Vocabulary size: **50,257 tokens**
- Context window: **1,024 tokens**
