"""
CNN Encoder: wraps a pretrained EfficientNetB0 or MobileNet backbone,
strips the classification head, and projects the resulting feature map
into a sequence of "visual tokens" for the Transformer encoder.

Parameter budget check (assignment requires backbone < 6M params):
    - efficientnet_b0   : ~5.3M params  (OK, but close to the limit — freezing
                            is recommended so gradients don't need to be computed)
    - mobilenet_v3_small: ~2.5M params  (safest margin)
    - mobilenet_v2       : ~3.4M params

Only the BACKBONE needs to be < 6M; the projection layer, positional
encoding, and Transformer itself are separate and not counted against
this limit (they're the "sequence modelling" part of the assignment).
"""

import sys
import os

import torch
import torch.nn as nn
import torchvision.models as models

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


class CNNEncoder(nn.Module):
    def __init__(self,
                 backbone_name: str = config.CNN_BACKBONE,
                 pretrained: bool = config.CNN_PRETRAINED,
                 freeze: bool = config.CNN_FREEZE,
                 d_model: int = config.D_MODEL):
        super().__init__()
        self.backbone_name = backbone_name

        if backbone_name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.efficientnet_b0(weights=weights)
            self.backbone = net.features          # conv feature extractor, drop classifier
            backbone_out_channels = 1280           # EfficientNetB0's final feature channels

        elif backbone_name == "mobilenet_v3_small":
            weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.mobilenet_v3_small(weights=weights)
            self.backbone = net.features
            backbone_out_channels = 576

        elif backbone_name == "mobilenet_v2":
            weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.mobilenet_v2(weights=weights)
            self.backbone = net.features
            backbone_out_channels = 1280

        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}. "
                              f"Choose 'efficientnet_b0', 'mobilenet_v3_small', or 'mobilenet_v2'.")

        n_params = count_params(self.backbone)
        print(f"[CNNEncoder] {backbone_name}: {n_params:,} params "
              f"({'OK, < 6M' if n_params < 6_000_000 else 'WARNING: exceeds 6M limit!'})")

        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
            print(f"[CNNEncoder] Backbone frozen (no gradient updates).")

        # Project CNN channel dimension -> d_model, so it matches the
        # Transformer's embedding size. A 1x1 conv is a cheap linear
        # projection applied per spatial location.
        self.projection = nn.Conv2d(backbone_out_channels, d_model, kernel_size=1)
        self.d_model = d_model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        images: (B, 3, H, W)
        returns: (B, num_patches, d_model)  -- a sequence of visual tokens,
                 ready to feed into the Transformer encoder.
        """
        feats = self.backbone(images)              # (B, C, H', W')  e.g. (B, 1280, 7, 7)
        feats = self.projection(feats)               # (B, d_model, H', W')
        B, D, H, W = feats.shape
        feats = feats.flatten(2)                     # (B, d_model, H'*W')
        feats = feats.permute(0, 2, 1)                # (B, num_patches, d_model)
        return feats


if __name__ == "__main__":
    # Quick manual test (run this file directly once torch is installed):
    #   python models/cnn_encoder.py
    encoder = CNNEncoder()
    dummy = torch.randn(2, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    out = encoder(dummy)
    print("Output shape:", out.shape)  # expect (2, 49, D_MODEL) for 224x224 input
