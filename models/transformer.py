"""
Transformer Encoder and Decoder, assembled from the primitives in
transformer_core.py. Follows the "Attention is All You Need" diagram:
    Encoder layer: Self-Attn -> Add&Norm -> FFN -> Add&Norm
    Decoder layer: Masked Self-Attn -> Add&Norm -> Cross-Attn -> Add&Norm -> FFN -> Add&Norm
"""

import sys
import os

import torch
import torch.nn as nn

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.transformer_core import MultiHeadAttention, PositionwiseFeedForward


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Self-attention block (Add & Norm around it — post-norm, as in original paper)
        attn_out, _ = self.self_attn(x, x, x, mask=mask)
        x = self.norm1(x + self.dropout(attn_out))

        # Feed-forward block
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)   # masked
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)  # attends to encoder output
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_output, self_mask=None, cross_mask=None):
        # Masked self-attention over caption tokens so far
        attn_out, _ = self.self_attn(x, x, x, mask=self_mask)
        x = self.norm1(x + self.dropout(attn_out))

        # Cross-attention: query = decoder state, key/value = encoder (image) output
        cross_out, cross_attn_weights = self.cross_attn(x, enc_output, enc_output, mask=cross_mask)
        x = self.norm2(x + self.dropout(cross_out))

        # Feed-forward block
        ffn_out = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_out))
        return x, cross_attn_weights


class TransformerEncoder(nn.Module):
    def __init__(self, d_model, num_layers, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        ])

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask=mask)
        return x


class TransformerDecoder(nn.Module):
    def __init__(self, d_model, num_layers, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        ])

    def forward(self, x, enc_output, self_mask=None, cross_mask=None):
        attn_weights = None
        for layer in self.layers:
            x, attn_weights = layer(x, enc_output, self_mask=self_mask, cross_mask=cross_mask)
        return x, attn_weights  # return last layer's cross-attn weights (useful for visualization)


if __name__ == "__main__":
    # Manual sanity test:
    #   python models/transformer.py
    from models.transformer_core import generate_causal_mask

    B, img_seq, cap_seq, d_model = 2, 49, 10, config.D_MODEL

    enc = TransformerEncoder(d_model, config.NUM_ENCODER_LAYERS, config.NUM_HEADS, config.FFN_DIM)
    dec = TransformerDecoder(d_model, config.NUM_DECODER_LAYERS, config.NUM_HEADS, config.FFN_DIM)

    img_feats = torch.randn(B, img_seq, d_model)     # from CNNEncoder
    cap_embed = torch.randn(B, cap_seq, d_model)       # from embedding layer

    enc_out = enc(img_feats)
    print("Encoder output:", enc_out.shape)  # (B, img_seq, d_model)

    causal = generate_causal_mask(cap_seq, cap_embed.device)
    dec_out, cross_attn = dec(cap_embed, enc_out, self_mask=causal)
    print("Decoder output:", dec_out.shape)          # (B, cap_seq, d_model)
    print("Cross-attn weights:", cross_attn.shape)     # (B, num_heads, cap_seq, img_seq)
