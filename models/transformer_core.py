"""
Transformer core, built entirely from scratch (no nn.Transformer*, no
nn.MultiheadAttention — per assignment rules).

Contains:
    - PositionalEncoding  (sinusoidal, as in the "Attention is All You Need" diagram)
    - MultiHeadAttention   (the fundamental building block)
    - PositionwiseFeedForward
"""

import math
import sys
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class PositionalEncoding(nn.Module):
    """
    Adds fixed sinusoidal position information to token/patch embeddings.
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )  # (d_model/2,)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model) so it broadcasts over batch

        # register as buffer: not a learnable parameter, but moves with .to(device)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, seq_len, d_model)"""
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    """
    Standard multi-head scaled dot-product attention, built from scratch.

    Works for all three use cases:
        - Encoder self-attention   (query=key=value=image features)
        - Decoder masked self-attn (query=key=value=caption embeddings, causal mask)
        - Decoder cross-attention  (query=caption embeddings, key=value=encoder output)
    """
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # dimension per head

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)  # output projection after concat

        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, seq, d_model) -> (B, num_heads, seq, d_k)"""
        B, seq_len, _ = x.shape
        x = x.view(B, seq_len, self.num_heads, self.d_k)
        return x.permute(0, 2, 1, 3)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, num_heads, seq, d_k) -> (B, seq, d_model)"""
        B, num_heads, seq_len, d_k = x.shape
        x = x.permute(0, 2, 1, 3).contiguous()
        return x.view(B, seq_len, num_heads * d_k)

    def forward(self, query, key, value, mask=None):
        """
        query: (B, q_len, d_model)
        key, value: (B, kv_len, d_model)
        mask: (B, 1, q_len, kv_len) or (B, 1, 1, kv_len) — True/1 = keep, False/0 = mask out
              (or additive -inf mask; we detect via dtype)
        returns: (B, q_len, d_model), attention_weights (B, num_heads, q_len, kv_len)
        """
        Q = self._split_heads(self.w_q(query))   # (B, h, q_len, d_k)
        K = self._split_heads(self.w_k(key))      # (B, h, kv_len, d_k)
        V = self._split_heads(self.w_v(value))    # (B, h, kv_len, d_k)

        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)  # (B, h, q_len, kv_len)

        if mask is not None:
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, float("-inf"))
            else:
                scores = scores + mask  # additive mask (already -inf where masked)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context = torch.matmul(attn_weights, V)   # (B, h, q_len, d_k)
        context = self._merge_heads(context)        # (B, q_len, d_model)

        output = self.w_o(context)
        return output, attn_weights


class PositionwiseFeedForward(nn.Module):
    """Two-layer FFN applied independently to each position: Linear -> ReLU -> Linear."""
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


def generate_causal_mask(seq_len: int, device) -> torch.Tensor:
    """
    Returns a boolean mask of shape (1, 1, seq_len, seq_len) where True = allowed.
    Position i may only attend to positions <= i (prevents seeing future tokens).
    """
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).bool()
    return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len)


def generate_padding_mask(token_ids: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """
    token_ids: (B, seq_len)
    returns: (B, 1, 1, seq_len) boolean mask, True = real token (attend), False = <pad>
    """
    mask = (token_ids != pad_idx)  # (B, seq_len)
    return mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, seq_len)


if __name__ == "__main__":
    # Manual sanity test (run once torch is installed locally):
    #   python models/transformer_core.py
    B, seq_len, d_model, num_heads = 2, 5, config.D_MODEL, config.NUM_HEADS
    x = torch.randn(B, seq_len, d_model)

    pe = PositionalEncoding(d_model)
    x_pe = pe(x)
    print("PositionalEncoding output shape:", x_pe.shape)

    mha = MultiHeadAttention(d_model, num_heads)
    causal_mask = generate_causal_mask(seq_len, x.device)
    out, attn = mha(x, x, x, mask=causal_mask)
    print("MHA output shape:", out.shape)          # (B, seq_len, d_model)
    print("Attention weights shape:", attn.shape)   # (B, num_heads, seq_len, seq_len)

    ffn = PositionwiseFeedForward(d_model, config.FFN_DIM)
    print("FFN output shape:", ffn(out).shape)
