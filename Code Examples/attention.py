"""
Transformer Attention from Scratch — Interview Reference
Implements: Scaled Dot-Product Attention + Multi-Head Attention + Causal Mask
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ─────────────────────────────────────────────
# 1. Scaled Dot-Product Attention
# ─────────────────────────────────────────────

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Args:
        Q: [batch, heads, seq_len, d_k]
        K: [batch, heads, seq_len, d_k]
        V: [batch, heads, seq_len, d_v]
        mask: [batch, 1, seq_len, seq_len] — 0 where attention should be blocked

    Returns:
        output:      [batch, heads, seq_len, d_v]
        attn_weights:[batch, heads, seq_len, seq_len]
    """
    d_k = Q.size(-1)

    # Step 1: QK^T / sqrt(d_k)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    # scores: [batch, heads, seq_len, seq_len]

    # Step 2: Apply causal or padding mask
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    # Step 3: Softmax over key dimension
    attn_weights = F.softmax(scores, dim=-1)

    # Step 4: Weighted sum of values
    output = torch.matmul(attn_weights, V)

    return output, attn_weights


# ─────────────────────────────────────────────
# 2. Causal Mask (lower-triangular)
# ─────────────────────────────────────────────

def make_causal_mask(seq_len, device='cpu'):
    """
    Returns a lower-triangular boolean mask.
    position i can attend to positions 0..i only.

    Shape: [1, 1, seq_len, seq_len]
    """
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).bool()
    return mask.unsqueeze(0).unsqueeze(0)


# ─────────────────────────────────────────────
# 3. Multi-Head Attention
# ─────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Self-Attention (or Cross-Attention).

    d_model: total embedding dimension (e.g. 768 for GPT-2 small)
    n_heads: number of attention heads (e.g. 12)
    d_head = d_model // n_heads (e.g. 64)
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        # Single projection matrices for all heads (fused for efficiency)
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x):
        """[batch, seq, d_model] → [batch, n_heads, seq, d_head]"""
        batch, seq, _ = x.shape
        x = x.view(batch, seq, self.n_heads, self.d_head)
        return x.transpose(1, 2)

    def merge_heads(self, x):
        """[batch, n_heads, seq, d_head] → [batch, seq, d_model]"""
        batch, _, seq, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch, seq, self.d_model)

    def forward(self, x, context=None, mask=None):
        """
        x:       [batch, seq_len, d_model]  — query source
        context: [batch, ctx_len, d_model]  — key/value source (None → self-attention)
        mask:    [batch, 1, seq_len, ctx_len]

        Returns: [batch, seq_len, d_model]
        """
        kv_source = context if context is not None else x

        Q = self.split_heads(self.W_Q(x))           # [B, H, S, d_head]
        K = self.split_heads(self.W_K(kv_source))   # [B, H, S, d_head]
        V = self.split_heads(self.W_V(kv_source))   # [B, H, S, d_head]

        attn_out, attn_weights = scaled_dot_product_attention(Q, K, V, mask)

        attn_out = self.dropout(attn_out)
        merged = self.merge_heads(attn_out)          # [B, S, d_model]
        output = self.W_O(merged)                    # [B, S, d_model]

        return output, attn_weights


# ─────────────────────────────────────────────
# 4. Quick sanity check
# ─────────────────────────────────────────────

if __name__ == '__main__':
    batch_size = 2
    seq_len    = 10
    d_model    = 64
    n_heads    = 8

    x = torch.randn(batch_size, seq_len, d_model)

    # Causal mask (decoder-style)
    mask = make_causal_mask(seq_len)

    mha = MultiHeadAttention(d_model=d_model, n_heads=n_heads)
    out, weights = mha(x, mask=mask)

    print(f"Input shape:         {x.shape}")
    print(f"Output shape:        {out.shape}")        # should be [2, 10, 64]
    print(f"Attention weights:   {weights.shape}")    # should be [2, 8, 10, 10]
    print(f"Attention row sums:  {weights[0, 0].sum(dim=-1)}")  # should all be ~1.0
