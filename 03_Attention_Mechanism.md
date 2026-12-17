# 03 — Attention Mechanism (Deep Dive)

---

## 1. The Core Idea

Attention answers the question:
> *"When processing token X, how much should I focus on each other token?"*

It computes a **weighted sum** of values, where the weights are determined by how well each key matches the query.

---

## 2. Scaled Dot-Product Attention

### Formula

```
Attention(Q, K, V) = softmax(QK^T / √d_k) · V
```

Where:
- **Q** (Query): What the current token is looking for  — shape `[seq_len, d_k]`
- **K** (Key): What each token advertises it contains — shape `[seq_len, d_k]`
- **V** (Value): The actual content each token contributes — shape `[seq_len, d_v]`
- **d_k**: Dimension of keys (used for scaling)

### Step-by-Step Walkthrough

**Step 1 — Project inputs to Q, K, V**
```
Q = X @ W_Q    # [seq_len, d_model] × [d_model, d_k] → [seq_len, d_k]
K = X @ W_K    # same
V = X @ W_V    # [seq_len, d_model] × [d_model, d_v] → [seq_len, d_v]
```

**Step 2 — Compute raw attention scores**
```
scores = Q @ K.T   # [seq_len, seq_len]
```
Each entry scores[i][j] = how much token i should attend to token j.

**Step 3 — Scale**
```
scores = scores / sqrt(d_k)
```
Without scaling, dot products grow large with d_k, pushing softmax into regions with tiny gradients.

**Step 4 — Mask (decoder only)**
```
scores = scores + mask   # -inf for future positions
```

**Step 5 — Softmax → attention weights**
```
attn_weights = softmax(scores, dim=-1)   # rows sum to 1
```

**Step 6 — Weighted sum of values**
```
output = attn_weights @ V   # [seq_len, d_v]
```

---

## 3. Why Scale by √d_k?

Without scaling:
- For d_k = 64: dot products have std ≈ 8
- Softmax of large values saturates → gradients vanish
- Model can't learn

With scaling by √d_k:
- Dot products have std ≈ 1 regardless of d_k
- Softmax is in a healthy regime
- Gradients flow properly

**Intuition**: If Q and K are random with mean 0, variance 1, then Q·K has variance d_k. Dividing by √d_k normalizes variance back to 1.

---

## 4. Multi-Head Attention

### Why Multiple Heads?

A single attention head focuses on one type of relationship. Multiple heads can simultaneously capture:
- Syntactic dependencies (subject-verb agreement)
- Semantic similarity
- Coreference (what "it" refers to)
- Positional relationships

### How It Works

Split d_model into h heads, each with d_head = d_model / h:

```
For each head i in [1..h]:
    Q_i = X @ W_Q_i    # [seq_len, d_head]
    K_i = X @ W_K_i
    V_i = X @ W_V_i
    head_i = Attention(Q_i, K_i, V_i)   # [seq_len, d_head]

MultiHead(X) = Concat(head_1, ..., head_h) @ W_O
#              [seq_len, d_model]          @ [d_model, d_model]
#              → [seq_len, d_model]
```

**GPT-2 Small**: d_model=768, h=12, d_head=64

### Parameter Count for Multi-Head Attention
- W_Q, W_K, W_V: each `d_model × d_model` = 768×768 = 589,824 params
- W_O: `d_model × d_model` = 589,824 params
- Total per layer: 4 × 589,824 ≈ **2.36M params**

---

## 5. Attention Patterns in Practice

Research shows different heads specialize:
- **Positional heads**: attend to adjacent tokens
- **Syntactic heads**: capture grammatical structure
- **Rare word heads**: attend heavily to unusual tokens
- **Coreference heads**: link pronouns to their referents

This specialization emerges from training, not design.

---

## 6. Cross-Attention (Encoder-Decoder Attention)

Used in the decoder to attend to the encoder's output.

```
Q = Decoder hidden state @ W_Q      # Queries from decoder
K = Encoder output @ W_K            # Keys from encoder
V = Encoder output @ W_V            # Values from encoder

output = softmax(QK^T / √d_k) @ V
```

Key difference from self-attention:
- Q, K, V come from **different** sources
- No masking needed (encoder output is fully computed)
- Allows decoder to focus on relevant input tokens

---

## 7. Attention Complexity

| Complexity | Self-Attention | RNN |
|-----------|---------------|-----|
| Compute | O(n² · d) | O(n · d²) |
| Memory | O(n²) | O(n) |
| Path length (long-range) | O(1) | O(n) |
| Parallelizable | Yes | No |

Self-attention is quadratic in sequence length — the main bottleneck for long contexts.

---

## 8. Efficient Attention Variants

### Flash Attention (Dao et al., 2022)
- Same mathematical result as standard attention
- Tiles computation to fit in GPU SRAM
- Avoids materializing full `n×n` attention matrix
- 2-4× faster, uses 5-20× less memory

### Sparse Attention
- Only attend to a subset of tokens (e.g., local window + global tokens)
- O(n√n) or O(n log n) complexity
- Used in Longformer, BigBird

### Linear Attention
- Approximate attention in O(n) time
- Kernel trick to avoid computing full n×n matrix
- Quality trade-off

### Grouped Query Attention (GQA)
- Group query heads share K/V heads
- LLaMA-2: 32 query heads, 8 K/V heads
- Reduces KV cache size by 4× without much quality loss

### Multi-Query Attention (MQA)
- All query heads share a single K/V head
- Extreme compression, fastest inference
- Used in PaLM, Falcon

---

## 9. Attention Visualization

For the sentence *"The bank can guarantee deposits will eventually cover future tuition costs"*:
- The word **"bank"** has high attention to **"deposits"** and **"cover"** (financial context)
- Different heads capture different word senses

This is why transformers disambiguate polysemy better than word2vec (which has a single embedding per word).

---

## 10. Self-Attention vs. Other Mechanisms

| Mechanism | How | Limitation |
|-----------|-----|-----------|
| Self-Attention | Every token attends to every other | O(n²) memory |
| Convolution | Fixed-size local context window | Can't capture long-range |
| RNN | Sequential, hidden state | O(n) path length, no parallelism |
| Attention + RNN | Attention over encoder states | Partial parallelism |

---

## 11. The QKV Intuition — Database Analogy

Think of attention like a **fuzzy database lookup**:

```
Database:
  Keys   = column names (what each row is about)
  Values = column data  (the actual content)

Query:
  Query  = the search term (what you're looking for)

Result:
  Weighted sum of all Values, based on Query-Key similarity
```

Unlike a real database (hard lookup), attention does a **soft lookup**: every key matches to some degree, the values are blended proportionally.

---

## 12. Positional Encoding: Sinusoidal vs. Learned vs. RoPE

### Sinusoidal (Original Transformer)
```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```
- Fixed, no parameters
- Different frequencies for different dimensions
- Dot product of PE(pos) and PE(pos+k) depends only on k → relative position

### Learned (GPT-2)
- Train a lookup table: position → vector
- More flexible, but can't extrapolate beyond training length

### RoPE — Rotary Position Embedding (LLaMA, GPT-NeoX)
- Encodes position by **rotating** Q and K vectors in 2D planes
- Position information is in the **relative** rotation angle
- Naturally handles relative positions
- Better length extrapolation than learned PE
- Now the dominant approach in modern LLMs

### ALiBi — Attention with Linear Biases
- Add a linear bias to attention scores based on key-query distance
- `score(i, j) = Q_i · K_j / √d_k - m|i-j|`
- No position parameters, excellent length generalization
