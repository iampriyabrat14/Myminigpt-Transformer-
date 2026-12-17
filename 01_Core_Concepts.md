# 01 — Core Concepts

---

## 1. Why Transformers?

### The Problem with RNNs
Before Transformers (2017), sequence modeling relied on **RNNs / LSTMs**:
- Process tokens **one at a time** (sequential — cannot parallelize)
- Struggle with **long-range dependencies** (vanishing gradient)
- Hidden state is a bottleneck — compresses entire history into a fixed vector

### The Transformer Solution
- Process **all tokens in parallel** using attention
- Every token directly attends to every other token — O(1) path length
- No recurrence, no convolution — just attention + feed-forward
- Scales with compute (more data + bigger model = better results)

**Key Paper**: *"Attention Is All You Need"* — Vaswani et al., 2017 (Google Brain)

---

## 2. The Core Task: Next-Token Prediction

Modern LLMs (GPT family) are trained on **next-token prediction** (also called causal language modeling):

```
Input:  "The cat sat on the"
Target: "mat"
```

The model learns to predict the most probable next token given all previous tokens. Do this across trillions of tokens and the model learns language, facts, reasoning, and code.

---

## 3. Tokenization

Raw text must be converted to numbers. Tokenization is the first step.

### Subword Tokenization (BPE — Byte Pair Encoding)
- GPT uses **Byte Pair Encoding (BPE)**
- Common words → single token; rare words → multiple tokens
- GPT-2 vocabulary: **50,257 tokens**

```
"unhappiness"  →  ["un", "happiness"]      # 2 tokens
"cat"          →  ["cat"]                  # 1 token
"ChatGPT"      →  ["Chat", "G", "PT"]      # 3 tokens
```

### Why BPE?
- Handles unknown words gracefully
- Efficient vocabulary size
- Works across languages

---

## 4. Token Embeddings

After tokenization, each token ID is mapped to a **dense vector** (the embedding).

```
Token ID  →  Embedding vector (d_model dimensions)
  42      →  [0.23, -0.15, 0.87, ..., 0.04]   # 768 numbers for GPT-2
```

- The **embedding matrix** E has shape `[vocab_size × d_model]`
- GPT-2: `[50,257 × 768]`
- Semantically similar tokens cluster together in this space
- Embeddings are **learned during training**

---

## 5. Positional Encoding

Attention is **permutation-invariant** — it treats tokens as a set, not a sequence.  
Positional encoding injects **order information**.

### Two Approaches

**Original Transformer (sinusoidal — fixed)**:
```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```
- Deterministic, no learned parameters
- Generalizes to longer sequences than seen in training

**GPT-2 (learned)**:
- Trains a separate **positional embedding matrix** of shape `[max_seq_len × d_model]`
- More flexible, but doesn't generalize beyond training length

**Final Embedding = Token Embedding + Positional Embedding**

---

## 6. What is Attention? (Intuition)

Imagine reading the sentence:
> *"The animal didn't cross the street because **it** was too tired."*

What does **"it"** refer to? "animal" or "street"?

Attention lets the model, when processing "it", look back at all other words and decide which ones are most relevant. Here, it would learn to attend strongly to "animal".

### Key Insight
- Each token **queries** what it's looking for
- Other tokens **advertise** what they contain (keys)
- The match between query and keys determines how much each token's **value** contributes to the output

---

## 7. Feed-Forward Network (MLP)

After attention, each token passes through a **feed-forward network independently**:

```
FFN(x) = GELU(x @ W1 + b1) @ W2 + b2
```

- Expands: `d_model → 4 × d_model`  (768 → 3,072 in GPT-2)
- Applies **GELU** activation (smooth version of ReLU)
- Compresses back: `4 × d_model → d_model`

**Role**: Stores factual knowledge and applies non-linear transformations that attention cannot.

---

## 8. Layer Normalization

Applied **before** each sub-layer (Pre-LN, used in GPT-2):

```
LayerNorm(x) = γ · (x - μ) / σ + β
```

- μ = mean, σ = std across features for each token
- γ, β = learned scale and shift
- Stabilizes training, prevents exploding/vanishing gradients

**Pre-LN vs Post-LN**:
- Post-LN (original paper): LN after residual — unstable for deep models
- Pre-LN (GPT-2 onward): LN before sub-layer — more stable

---

## 9. Residual Connections

Every sub-layer (attention + FFN) is wrapped with a **residual (skip) connection**:

```
output = LayerNorm(x + SubLayer(x))
```

Benefits:
- Prevents **vanishing gradients** — gradient flows directly through the skip path
- Allows early layers to learn simpler functions
- Enables training of **very deep networks** (100+ layers)

---

## 10. Output: Logits → Probabilities

After the final transformer block:

1. **Linear projection**: maps `d_model → vocab_size` (768 → 50,257)
2. **Softmax**: converts raw scores (logits) to probabilities
3. **Sampling**: pick next token based on temperature, top-k, top-p

```python
logits = hidden_state @ embedding_matrix.T   # tied weights in GPT-2
probs  = softmax(logits / temperature)
token  = sample(probs)
```

---

## 11. Sampling Parameters

| Parameter | What It Does | Effect |
|-----------|-------------|--------|
| **Temperature** | Divide logits by T before softmax | T<1 → confident/deterministic; T>1 → creative/random |
| **Top-k** | Keep only top k tokens | Removes unlikely tokens from sampling pool |
| **Top-p (nucleus)** | Keep smallest set with cumulative prob ≥ p | Dynamic version of top-k; adapts to distribution shape |
| **Greedy** | Always pick argmax | Deterministic but repetitive |

---

## 12. Training Objective

**Cross-entropy loss** on next-token prediction:

```
Loss = -Σ log P(token_t | token_1, ..., token_{t-1})
```

The model is trained to maximize the probability of the actual next token.

**Teacher forcing**: During training, use ground-truth previous tokens as input (not predictions), making training stable and parallelizable.
