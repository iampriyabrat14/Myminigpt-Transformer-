"""
GPT-style Decoder-Only Transformer — Interview Reference
Covers: Embedding, Positional Encoding, Transformer Block, Language Model Head

Architecture matches GPT-2 small (configurable):
  d_model=768, n_heads=12, n_layers=12, d_ff=3072, vocab_size=50257
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from attention import MultiHeadAttention, make_causal_mask


# ─────────────────────────────────────────────
# 1. Sinusoidal Positional Encoding
# ─────────────────────────────────────────────

class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal PE (original Transformer paper)."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        PE = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        PE[:, 0::2] = torch.sin(pos * div)
        PE[:, 1::2] = torch.cos(pos * div)
        PE = PE.unsqueeze(0)                    # [1, max_len, d_model]
        self.register_buffer('PE', PE)

    def forward(self, x):
        """x: [batch, seq_len, d_model]"""
        x = x + self.PE[:, :x.size(1)]
        return self.dropout(x)


# ─────────────────────────────────────────────
# 2. Feed-Forward Network (Position-wise MLP)
# ─────────────────────────────────────────────

class FeedForward(nn.Module):
    """
    Two-layer MLP applied independently per token.
    Expansion ratio 4× is standard (GPT-2, BERT).
    """

    def __init__(self, d_model: int, d_ff: int = None, dropout: float = 0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


# ─────────────────────────────────────────────
# 3. Transformer Block (Decoder-only, Pre-LN)
# ─────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """
    Pre-LayerNorm decoder block (GPT-2 style):
      x = x + Attention(LN(x))
      x = x + FFN(LN(x))
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int = None, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn  = FeedForward(d_model, d_ff, dropout)

    def forward(self, x, mask=None):
        """x: [batch, seq_len, d_model]"""
        # Self-attention with residual
        attn_out, _ = self.attn(self.ln1(x), mask=mask)
        x = x + attn_out

        # FFN with residual
        x = x + self.ffn(self.ln2(x))

        return x


# ─────────────────────────────────────────────
# 4. GPT-style Language Model
# ─────────────────────────────────────────────

class GPTLanguageModel(nn.Module):
    """
    Decoder-only Transformer for causal language modeling.

    Parameters (GPT-2 small defaults):
        vocab_size = 50257
        d_model    = 768
        n_heads    = 12
        n_layers   = 12
        max_len    = 1024
        d_ff       = 3072  (auto: 4 × d_model)
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        max_len: int = 512,
        d_ff: int = None,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_len, dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        self.ln_final = nn.LayerNorm(d_model)
        self.lm_head  = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying — share embedding and lm_head weights (standard GPT trick)
        self.lm_head.weight = self.token_embedding.weight

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, targets=None):
        """
        input_ids: [batch, seq_len]  — token IDs
        targets:   [batch, seq_len]  — ground-truth next token IDs (optional)

        Returns:
            logits: [batch, seq_len, vocab_size]
            loss:   scalar cross-entropy loss (if targets provided)
        """
        batch, seq_len = input_ids.shape
        device = input_ids.device

        # Embeddings
        x = self.token_embedding(input_ids)   # [B, S, d_model]
        x = self.pos_encoding(x)

        # Causal mask — token i cannot attend to j > i
        mask = make_causal_mask(seq_len, device=device)

        # Transformer blocks
        for block in self.blocks:
            x = block(x, mask=mask)

        x = self.ln_final(x)
        logits = self.lm_head(x)              # [B, S, vocab_size]

        loss = None
        if targets is not None:
            # Shift: predict token t+1 from token t
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                targets[:, 1:].reshape(-1),
                ignore_index=-1,
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=50, temperature=1.0, top_k=50):
        """
        Autoregressive text generation.

        input_ids: [1, prompt_len]  — starting token IDs
        Returns:   [1, prompt_len + max_new_tokens]
        """
        self.eval()
        for _ in range(max_new_tokens):
            logits, _ = self(input_ids)
            next_logits = logits[:, -1, :] / temperature  # [1, vocab_size]

            # Top-k filtering
            if top_k > 0:
                values, _ = torch.topk(next_logits, top_k)
                threshold = values[:, -1].unsqueeze(-1)
                next_logits = next_logits.masked_fill(next_logits < threshold, float('-inf'))

            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # [1, 1]
            input_ids = torch.cat([input_ids, next_token], dim=1)

        return input_ids


# ─────────────────────────────────────────────
# 5. Parameter count helper
# ─────────────────────────────────────────────

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters:     {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    return total


# ─────────────────────────────────────────────
# 6. Quick sanity check
# ─────────────────────────────────────────────

if __name__ == '__main__':
    VOCAB_SIZE = 1000
    D_MODEL    = 128
    N_HEADS    = 4
    N_LAYERS   = 2
    MAX_LEN    = 64

    model = GPTLanguageModel(
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        max_len=MAX_LEN,
    )

    count_parameters(model)

    # Forward pass
    batch = torch.randint(0, VOCAB_SIZE, (2, 16))  # [batch=2, seq_len=16]
    targets = torch.randint(0, VOCAB_SIZE, (2, 16))

    logits, loss = model(batch, targets)
    print(f"\nLogits shape: {logits.shape}")        # [2, 16, 1000]
    print(f"Training loss: {loss.item():.4f}")

    # Generation
    prompt = torch.randint(0, VOCAB_SIZE, (1, 5))  # 5-token prompt
    generated = model.generate(prompt, max_new_tokens=10, temperature=0.8, top_k=20)
    print(f"\nPrompt length:    {prompt.shape[1]}")
    print(f"Generated length: {generated.shape[1]}")  # should be 15
