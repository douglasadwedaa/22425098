"""
Full Vision-Language Model: CNN encoder (image -> visual tokens) feeds the
Transformer encoder; captions feed the Transformer decoder via masked
self-attention + cross-attention to the encoder output.
"""

import sys
import os
import math

import torch
import torch.nn as nn

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.cnn_encoder import CNNEncoder
from models.transformer import TransformerEncoder, TransformerDecoder
from models.transformer_core import (
    PositionalEncoding,
    generate_causal_mask,
    generate_padding_mask,
)


class ImageCaptioningTransformer(nn.Module):
    def __init__(self,
                 vocab_size: int,
                 pad_idx: int,
                 d_model: int = config.D_MODEL,
                 num_encoder_layers: int = config.NUM_ENCODER_LAYERS,
                 num_decoder_layers: int = config.NUM_DECODER_LAYERS,
                 num_heads: int = config.NUM_HEADS,
                 d_ff: int = config.FFN_DIM,
                 dropout: float = config.DROPOUT):
        super().__init__()
        self.pad_idx = pad_idx
        self.d_model = d_model

        # --- Vision side ---
        self.cnn_encoder = CNNEncoder(d_model=d_model)
        self.img_pos_encoding = PositionalEncoding(d_model, max_len=500, dropout=dropout)
        self.transformer_encoder = TransformerEncoder(
            d_model, num_encoder_layers, num_heads, d_ff, dropout
        )

        # --- Language side ---
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.token_pos_encoding = PositionalEncoding(d_model, max_len=config.MAX_CAPTION_LEN, dropout=dropout)
        self.transformer_decoder = TransformerDecoder(
            d_model, num_decoder_layers, num_heads, d_ff, dropout
        )

        # --- Output head ---
        self.output_proj = nn.Linear(d_model, vocab_size)

        # Scale embeddings by sqrt(d_model), as in the original Transformer paper —
        # keeps embedding magnitude comparable to the positional encoding signal.
        self.embed_scale = math.sqrt(d_model)

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """images: (B, 3, H, W) -> encoder output (B, num_patches, d_model)"""
        visual_tokens = self.cnn_encoder(images)          # (B, num_patches, d_model)
        visual_tokens = self.img_pos_encoding(visual_tokens)
        enc_output = self.transformer_encoder(visual_tokens)  # no mask needed (no padding among patches)
        return enc_output

    def decode(self, captions_in: torch.Tensor, enc_output: torch.Tensor) -> torch.Tensor:
        """
        captions_in: (B, seq_len) token ids, e.g. captions[:, :-1] (teacher forcing input)
        enc_output: (B, num_patches, d_model) from encode_image()
        returns: logits (B, seq_len, vocab_size)
        """
        B, seq_len = captions_in.shape
        device = captions_in.device

        # Masks: decoder can't see future tokens, and shouldn't attend to <pad> positions
        causal_mask = generate_causal_mask(seq_len, device)                 # (1,1,seq,seq)
        pad_mask = generate_padding_mask(captions_in, self.pad_idx)          # (B,1,1,seq)
        self_mask = causal_mask & pad_mask   # broadcasts to (B,1,seq,seq)

        x = self.token_embedding(captions_in) * self.embed_scale
        x = self.token_pos_encoding(x)

        dec_output, _ = self.transformer_decoder(x, enc_output, self_mask=self_mask)
        logits = self.output_proj(dec_output)  # (B, seq_len, vocab_size)
        return logits

    def forward(self, images: torch.Tensor, captions_in: torch.Tensor) -> torch.Tensor:
        """
        Full training forward pass (teacher forcing).
        images: (B, 3, H, W)
        captions_in: (B, seq_len) = captions[:, :-1]  (excludes <end>)
        returns: logits (B, seq_len, vocab_size) to compare against captions[:, 1:]
        """
        enc_output = self.encode_image(images)
        logits = self.decode(captions_in, enc_output)
        return logits

    @torch.no_grad()
    def generate_greedy(self, images: torch.Tensor, start_idx: int, end_idx: int,
                         max_len: int = config.MAX_GEN_LEN) -> torch.Tensor:
        """
        Greedy decoding for inference. images: (B, 3, H, W)
        returns: (B, generated_len) token ids, including <start> but stopping at <end>.
        """
        self.eval()
        device = images.device
        B = images.size(0)

        enc_output = self.encode_image(images)

        generated = torch.full((B, 1), start_idx, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_len - 1):
            logits = self.decode(generated, enc_output)   # (B, cur_len, vocab)
            next_token_logits = logits[:, -1, :]            # (B, vocab)
            next_token = next_token_logits.argmax(dim=-1, keepdim=True)  # (B, 1)

            # Once a sequence hits <end>, keep emitting <end> so it doesn't drift
            next_token = torch.where(finished.unsqueeze(1), torch.full_like(next_token, end_idx), next_token)
            generated = torch.cat([generated, next_token], dim=1)

            finished = finished | (next_token.squeeze(1) == end_idx)
            if finished.all():
                break

        return generated


if __name__ == "__main__":
    # Manual sanity test:
    #   python models/captioner.py
    VOCAB_SIZE = 500
    PAD_IDX = 0
    model = ImageCaptioningTransformer(vocab_size=VOCAB_SIZE, pad_idx=PAD_IDX)

    B = 2
    images = torch.randn(B, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    captions_in = torch.randint(0, VOCAB_SIZE, (B, 12))

    logits = model(images, captions_in)
    print("Training forward logits shape:", logits.shape)  # (B, 12, VOCAB_SIZE)

    generated = model.generate_greedy(images, start_idx=1, end_idx=2, max_len=15)
    print("Greedy generation shape:", generated.shape)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,} | Trainable: {trainable_params:,}")
