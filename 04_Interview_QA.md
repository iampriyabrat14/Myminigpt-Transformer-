# 04 — Interview Q&A (60+ Questions)

Questions are grouped by category and difficulty. Star ratings: ⭐ Easy | ⭐⭐ Medium | ⭐⭐⭐ Hard

---

## SECTION 1: Fundamentals

**Q1 ⭐ What is a Transformer?**
A neural network architecture that processes sequences using self-attention instead of recurrence or convolution. Introduced in *"Attention Is All You Need"* (2017). All tokens are processed in parallel, making it highly scalable.

---

**Q2 ⭐ Why did Transformers replace RNNs/LSTMs?**
Three key reasons:
1. **Parallelism**: RNNs process tokens sequentially; Transformers process all tokens at once → much faster training
2. **Long-range dependencies**: RNNs need O(n) steps to relate distant tokens; attention does it in O(1)
3. **Scalability**: Transformers scale predictably with data and compute (power laws); RNNs hit quality ceilings

---

**Q3 ⭐ What is the attention mechanism in one sentence?**
Attention computes a weighted sum of value vectors, where weights are determined by the similarity between query and key vectors.

---

**Q4 ⭐ What are Q, K, and V in attention?**
- **Q (Query)**: What the current token is looking for
- **K (Key)**: What each token has to offer (label)
- **V (Value)**: The actual content each token contributes
They are all linear projections of the input embeddings, learned during training.

---

**Q5 ⭐ What is positional encoding and why is it needed?**
Attention is permutation-invariant — shuffling token order produces the same attention weights. Positional encoding adds order information by adding position-dependent vectors to the token embeddings before any processing.

---

**Q6 ⭐ What is tokenization? What is BPE?**
Tokenization splits raw text into discrete units (tokens) that the model can process. BPE (Byte Pair Encoding) is a subword algorithm: starts with characters, iteratively merges the most frequent pairs. Handles unknown words by breaking them into known subwords.

---

**Q7 ⭐ What is a token embedding?**
A learned mapping from a token ID to a dense vector in ℝ^d_model. Semantically similar tokens cluster together in this embedding space. The embedding matrix has shape `[vocab_size × d_model]`.

---

**Q8 ⭐ What does "next-token prediction" mean?**
The model is trained to predict the most probable next token given all previous tokens. This autoregressive objective is the core training task for GPT-style models and gives rise to emergent language understanding.

---

## SECTION 2: Attention Mechanism

**Q9 ⭐ Write the attention formula.**
```
Attention(Q, K, V) = softmax(QK^T / √d_k) · V
```

---

**Q10 ⭐ Why do we scale by √d_k?**
When d_k is large, dot products grow large in magnitude, pushing softmax into saturation regions where gradients are nearly zero. Scaling by √d_k keeps the dot products in a reasonable range, maintaining stable gradients.

---

**Q11 ⭐⭐ What is multi-head attention and why use it?**
Run attention h times in parallel with different learned projections. Each head can specialize in capturing different types of relationships (syntactic, semantic, positional, coreference). Outputs are concatenated and projected back to d_model. With h heads, each has d_head = d_model/h dimensions.

---

**Q12 ⭐⭐ What is causal masking (autoregressive masking)?**
Setting attention scores for future token positions to -∞ before softmax, so they become 0 after softmax. This ensures that during training, when predicting token t, the model cannot access tokens t+1, t+2, ... Enables training all positions in parallel while maintaining the autoregressive property.

---

**Q13 ⭐⭐ What is cross-attention?**
Attention where Q comes from the decoder and K, V come from the encoder output. Allows the decoder to attend to relevant parts of the input sequence when generating each output token. Used in encoder-decoder models (T5, original Transformer).

---

**Q14 ⭐⭐ What is the time and space complexity of self-attention?**
- Time: O(n² · d) — quadratic in sequence length
- Memory: O(n²) for the attention matrix
This is the main bottleneck for long contexts. Solutions: Flash Attention, sparse attention, linear attention.

---

**Q15 ⭐⭐ How does Flash Attention differ from standard attention?**
Flash Attention computes the exact same result but tiles the computation into blocks that fit in GPU SRAM, avoiding materializing the full n×n attention matrix in HBM (slow GPU memory). Result: same math, ~2-4× faster, 5-20× less memory.

---

**Q16 ⭐⭐ What is the difference between self-attention and cross-attention?**
- Self-attention: Q, K, V all come from the same sequence
- Cross-attention: Q from one sequence (decoder), K/V from another (encoder output)
Self-attention is used to integrate information within a sequence; cross-attention bridges two sequences.

---

**Q17 ⭐⭐⭐ How does RoPE (Rotary Position Embedding) work?**
RoPE encodes position by rotating query and key vectors in 2D subspaces using rotation matrices. The rotation angle is proportional to position. Because dot product of Q and K becomes sensitive to their relative position angle, the model learns relative position natively. Benefits: works for any sequence length, better length generalization, no added parameters.

---

**Q18 ⭐⭐⭐ What is Grouped Query Attention (GQA)?**
A compromise between Multi-Head Attention (MHA) and Multi-Query Attention (MQA). Queries are split into groups; each group shares one set of K/V heads. LLaMA-2 uses 32 query heads and 8 K/V heads. Reduces KV cache size by 4× with minimal quality loss compared to MHA.

---

## SECTION 3: Architecture & Training

**Q19 ⭐ What are the main components of a Transformer block?**
1. Multi-Head Self-Attention
2. Feed-Forward Network (MLP)
3. Layer Normalization (applied to each)
4. Residual (skip) connections around each sub-layer

---

**Q20 ⭐ What does the Feed-Forward Network do in a Transformer?**
The FFN processes each token independently (unlike attention which mixes tokens). It expands the dimension (d_model → 4×d_model), applies a non-linear activation (GELU or SwiGLU), then compresses back. Hypothesized to store factual knowledge; attention focuses on routing, FFN stores facts.

---

**Q21 ⭐ What is a residual (skip) connection?**
Adding the input of a sub-layer directly to its output: `output = x + SubLayer(x)`. Prevents vanishing gradients by providing a gradient highway. Enables training of very deep networks (100+ layers).

---

**Q22 ⭐ What is Layer Normalization?**
Normalizes activations across the feature dimension for each token:
```
LayerNorm(x) = γ · (x - μ) / σ + β
```
γ, β are learned. Stabilizes training by keeping activations in a consistent range.

---

**Q23 ⭐⭐ What is the difference between Pre-LN and Post-LN?**
- **Post-LN** (original paper): LN applied after residual addition. Unstable for deep models.
- **Pre-LN** (GPT-2 onwards): LN applied before each sub-layer. More stable, allows training very deep models without warmup tricks.

---

**Q24 ⭐⭐ What is weight tying in language models?**
The input token embedding matrix and the output linear projection share the same weight matrix (transposed). Reduces parameters (saves ~38M for GPT-2), acts as regularization, and ensures consistent token representations between input and output.

---

**Q25 ⭐⭐ What is the difference between GPT and BERT?**
- **GPT**: Decoder-only, causal attention, trained on next-token prediction (left-to-right). Best for generation.
- **BERT**: Encoder-only, bidirectional attention, trained on Masked LM + Next Sentence Prediction. Best for understanding/classification.
GPT can see only past tokens; BERT can see all tokens simultaneously.

---

**Q26 ⭐⭐ What is teacher forcing?**
During training, instead of feeding the model's own predictions back as inputs, we feed the ground-truth previous tokens. This makes training stable (no error accumulation) and parallelizable (all positions computed simultaneously). Downside: training/inference distribution mismatch (exposure bias).

---

**Q27 ⭐⭐ What is the KV cache and why is it important?**
During autoregressive inference, K and V matrices for all previous tokens would be recomputed at every step. KV cache stores these once and only computes K/V for the new token. Reduces inference compute from O(n²) to O(n) per token. Critical for production LLM serving; memory is the bottleneck.

---

**Q28 ⭐⭐⭐ Explain the Chinchilla scaling laws.**
Hoffmann et al. (2022) found that for a given compute budget, the optimal strategy is to scale model size and training tokens equally (≈20 tokens per parameter). Prior models (GPT-3) were over-sized relative to training data. Implication: smaller models trained on more data can outperform larger undertrained models.

---

**Q29 ⭐⭐⭐ What is RLHF?**
Reinforcement Learning from Human Feedback. Three stages:
1. **SFT**: Fine-tune base model on curated demonstrations
2. **Reward Model**: Train a model to predict human preference between two outputs
3. **RL (PPO)**: Fine-tune the SFT model to maximize reward model score

Used to align GPT-4, Claude, LLaMA-2-Chat etc. to be helpful, harmless, and honest.

---

## SECTION 4: Comparison & Tradeoffs

**Q30 ⭐ What is the difference between encoder-only, decoder-only, and encoder-decoder models?**
- **Encoder-only** (BERT): Bidirectional attention, good for understanding tasks
- **Decoder-only** (GPT): Causal attention, good for generation
- **Encoder-decoder** (T5, original Transformer): Encoder processes input bidirectionally, decoder generates output autoregressively. Best for seq2seq tasks (translation, summarization)

---

**Q31 ⭐⭐ Why does self-attention capture long-range dependencies better than RNNs?**
Any two tokens are directly connected by one attention operation regardless of their distance. In RNNs, information from token 1 must pass through n-1 hidden states to reach token n, causing vanishing gradients. Transformers have constant path length O(1) between any two positions.

---

**Q32 ⭐⭐ What are the tradeoffs between attention heads: MHA vs MQA vs GQA?**
- **MHA**: Best quality, most memory (full KV per head)
- **MQA**: Fastest inference, smallest KV cache, quality drops slightly
- **GQA**: Best balance — groups share KV heads, 4-8× KV reduction with minimal quality loss
Modern LLMs (LLaMA-2/3, Mistral) use GQA.

---

**Q33 ⭐⭐ What is perplexity in language modeling?**
Perplexity = exp(average cross-entropy loss). Measures how "surprised" the model is by the test data. Lower perplexity = better model. Perplexity of k means the model is as uncertain as uniformly guessing among k options at each step.

---

**Q34 ⭐⭐ What is the difference between fine-tuning and prompting?**
- **Fine-tuning**: Update model weights on task-specific data. Better performance, more compute, can forget (catastrophic forgetting).
- **Prompting**: Provide instructions/examples in context, no weight updates. Zero-shot or few-shot. Limited by context window, but flexible.
- **PEFT (LoRA, adapters)**: Fine-tune a small number of parameters. Best of both worlds.

---

**Q35 ⭐⭐⭐ What is LoRA and how does it work?**
Low-Rank Adaptation. Instead of fine-tuning all weights W, add a low-rank decomposition:
```
W_new = W + B @ A    where B ∈ R^{d×r}, A ∈ R^{r×k}, r << min(d,k)
```
Only A and B are trained. If r=8 and d=k=768: original has 589K params, LoRA has 2×8×768=12K params (50× fewer). At inference, BA can be merged into W with zero overhead.

---

## SECTION 5: Practical & System-Level

**Q36 ⭐ What is temperature in LLM sampling?**
Logits are divided by temperature before softmax. T<1 sharpens the distribution (more deterministic); T>1 flattens it (more random/creative). T=0 is greedy decoding (always pick the top token).

---

**Q37 ⭐ What is top-p (nucleus) sampling?**
Sort tokens by probability, include tokens from highest to lowest until cumulative probability ≥ p. Sample from this subset. Dynamically adjusts the candidate set size: confident distributions → small set; uncertain distributions → larger set.

---

**Q38 ⭐⭐ How does beam search work?**
Maintain k (beam width) candidate sequences simultaneously. At each step, expand all candidates by all vocabulary options and keep only the k highest-probability sequences. More thorough than greedy (k=1), better for structured outputs (translation, code). Doesn't work well for open-ended generation (produces repetitive text).

---

**Q39 ⭐⭐ What causes hallucination in LLMs?**
Multiple factors:
1. Training data contains false information
2. Model overgeneralizes patterns beyond its knowledge
3. No explicit factual grounding — just statistical pattern matching
4. Autoregressive generation: once a wrong token is sampled, subsequent tokens conditionalize on it
Mitigations: RAG (retrieval-augmented generation), RLHF, constitutional AI, grounded decoding.

---

**Q40 ⭐⭐ What is RAG (Retrieval-Augmented Generation)?**
Augment LLM generation with retrieved documents. Steps:
1. Embed query and documents with an embedding model
2. Retrieve top-k relevant chunks (vector similarity search, e.g., cosine)
3. Inject retrieved context into the prompt
4. Model generates based on both its parametric knowledge and retrieved context
Reduces hallucination for knowledge-intensive tasks without full retraining.

---

**Q41 ⭐⭐ What is quantization in LLMs?**
Reducing the numerical precision of model weights (float32 → float16 → int8 → int4). Tradeoffs:
- **FP16/BF16**: ~2× memory savings, minimal quality loss, recommended default
- **INT8**: ~4× savings, slight quality loss
- **INT4**: ~8× savings, noticeable quality loss for some tasks
Techniques: GPTQ (post-training quantization), QLoRA (int4 base + FP16 LoRA adapters).

---

**Q42 ⭐⭐⭐ How does tensor parallelism work?**
Split model weights across multiple GPUs. For a linear layer `y = xW`, split W column-wise across GPUs: each GPU holds `W[:, i:j]` and computes its slice. Results are summed (AllReduce). Enables models larger than a single GPU's memory. Used with pipeline parallelism for very large models.

---

**Q43 ⭐⭐⭐ What is speculative decoding?**
Use a small "draft" model to generate k tokens autoregressively, then verify all k tokens with the large model in a single forward pass. If accepted, get k tokens for the cost of ~1 large-model step + 1 small-model step. Achieves 2-3× throughput improvement with identical output distribution.

---

## SECTION 6: Advanced Topics

**Q44 ⭐⭐ What is the difference between masked LM and causal LM?**
- **Masked LM (BERT)**: Randomly mask 15% of tokens, predict them. Model sees full context (bidirectional). Can't be used directly for generation.
- **Causal LM (GPT)**: Predict next token given only past tokens (left-to-right). Naturally supports generation. Can do few-shot prompting.

---

**Q45 ⭐⭐ What is emergent behavior in LLMs?**
Capabilities that appear suddenly at certain model scales without being explicitly trained. Examples: few-shot learning, chain-of-thought reasoning, code generation, arithmetic. Not present in small models, appear sharply above a threshold. Controversial — some argue they're gradual but hard to measure.

---

**Q46 ⭐⭐ What is chain-of-thought prompting?**
Prompting the model to produce intermediate reasoning steps before the final answer:
`"Let's think step by step..."`. Significantly improves performance on multi-step reasoning tasks (math, logic). Works because the intermediate tokens give the model more computation budget and surface latent reasoning capabilities.

---

**Q47 ⭐⭐⭐ How does BERT's masked language modeling training work?**
15% of tokens are selected. Of these:
- 80% replaced with [MASK] token
- 10% replaced with a random token
- 10% kept unchanged
Model predicts the original token. The 10% random + 10% unchanged prevent the model from only learning to handle [MASK] tokens. Bidirectional context → richer representations.

---

**Q48 ⭐⭐⭐ What is the vanishing gradient problem and how do Transformers solve it?**
In deep networks, gradients shrink exponentially with depth during backprop, making early layers learn extremely slowly. Transformers mitigate via:
1. **Residual connections**: gradient highway bypasses sub-layers
2. **Layer normalization**: keeps activations in a healthy range
3. **Attention's direct connections**: any token can directly influence any other via attention, providing short gradient paths

---

**Q49 ⭐⭐⭐ What is catastrophic forgetting, and how is it addressed?**
When fine-tuning on new data, the model forgets previously learned knowledge. Addressed by:
- **PEFT (LoRA, adapters)**: Only train small modules, base weights unchanged
- **Elastic Weight Consolidation (EWC)**: Penalize large changes to weights important for old tasks
- **Continual pretraining**: Mix new data with replay of old data
- **Prompt tuning**: Only train soft prompt embeddings

---

**Q50 ⭐⭐⭐ What is the attention sink phenomenon?**
Observed in LLMs: the first token (often a period, BOS, or sink token) accumulates disproportionately high attention weights from nearly all other tokens. This provides a "dump" for attention that doesn't need to go anywhere meaningful. StreamingLLM exploits this by keeping the first few tokens + recent window in KV cache for infinite-length generation.

---

## SECTION 7: BERT-Specific

**Q51 ⭐ What does BERT stand for?**
Bidirectional Encoder Representations from Transformers.

**Q52 ⭐⭐ Why is BERT bidirectional? How is this achieved?**
BERT uses full (non-causal) self-attention — every token attends to every other token in both directions. This is possible because BERT is not generative; it's trained on masked token prediction rather than next-token prediction, so it doesn't need to hide future tokens.

**Q53 ⭐⭐ What tasks is BERT best suited for?**
Classification (sentiment, intent), Named Entity Recognition, Question Answering (extractive), Semantic Similarity, Natural Language Inference. Generally: tasks requiring understanding rather than generation.

---

## SECTION 8: Coding/Implementation Questions

**Q54 ⭐ What is the shape of the attention weight matrix?**
`[batch_size, n_heads, seq_len, seq_len]`

**Q55 ⭐⭐ How would you implement scaled dot-product attention in PyTorch?**
```python
import torch
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    attn_weights = F.softmax(scores, dim=-1)
    return torch.matmul(attn_weights, V), attn_weights
```

**Q56 ⭐⭐ What does `masked_fill` do in the attention implementation?**
Replaces values in the attention score tensor at positions where the mask is 0 (or False) with -inf. After softmax, these positions become 0, effectively removing their contribution.

**Q57 ⭐⭐ How would you implement positional encoding?**
```python
import torch
import math

def sinusoidal_positional_encoding(seq_len, d_model):
    PE = torch.zeros(seq_len, d_model)
    pos = torch.arange(seq_len).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
    PE[:, 0::2] = torch.sin(pos * div)
    PE[:, 1::2] = torch.cos(pos * div)
    return PE
```

---

## SECTION 9: Quick-Fire Conceptual

**Q58** What activation function does GPT-2 use in its FFN? → **GELU**

**Q59** What activation does LLaMA use? → **SwiGLU**

**Q60** In GPT-2, what is 4× d_model? → **3,072** (4 × 768)

**Q61** What does softmax output? → A **probability distribution** that sums to 1

**Q62** What prevents the model from attending to future tokens during training? → **Causal mask** (-inf before softmax)

**Q63** What is the difference between tokens and words? → Tokens are subword units; one word can be multiple tokens

**Q64** What is the purpose of dropout in Transformers? → **Regularization** — randomly zero activations during training to prevent overfitting

**Q65** What is perplexity? → `exp(cross-entropy loss)` — lower = better language model

**Q66** What does GELU stand for? → **Gaussian Error Linear Unit** — smooth approximation of ReLU

**Q67** What is the maximum context window of GPT-2? → **1,024 tokens**

**Q68** Why do we use LayerNorm instead of BatchNorm in Transformers? → BatchNorm normalizes across the batch dimension, which is problematic for variable-length sequences and small batch sizes during inference. LayerNorm normalizes across features for each token independently — no batch dependency.

---

## Bonus: "Explain Like I'm Interviewing" Answers

### "Explain attention to a 5-year-old"
*"Imagine you're reading a book. When you reach the word 'it', you look back at the whole sentence to figure out what 'it' refers to. Attention is the mechanism that teaches the computer to do the same — look at all words and decide which ones matter most for understanding the current word."*

### "What's the single most important innovation of the Transformer?"
*"Self-attention with parallelism. By replacing sequential recurrence with parallel attention, every token can directly see every other token in one step — enabling both efficient training and rich contextual representations that capture long-range dependencies."*

### "Why do larger models perform better?"
*"Scaling laws show that model capability follows a power law with respect to parameters, data, and compute. Larger models develop emergent capabilities — abilities that smaller models simply don't have. The weights store more knowledge, and the additional capacity allows the model to learn more complex abstractions from the same training data."*
