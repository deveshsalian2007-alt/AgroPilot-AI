"""Lightweight U-Net for Sentinel-1 binary water segmentation.

Designed for 6GB VRAM (RTX 4050 Laptop) with:
- 2 input channels (VV, VH)
- 1 output channel (water probability logit)
- 4-level encoder (32->64->128->256 channels) — smaller than standard for memory
- Skip connections with concatenation
- Batch normalization for training stability
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Two 3x3 convolutions with BatchNorm and ReLU."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """Lightweight U-Net for binary segmentation.

    Args:
        in_channels: Number of input bands (default 2 for VV/VH).
        base_channels: Number of channels in the first encoder level.
        num_levels: Number of encoder/decoder levels.
    """

    def __init__(self, in_channels: int = 2, base_channels: int = 32,
                 num_levels: int = 4):
        super().__init__()
        self.num_levels = num_levels

        # Encoder
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        ch_in = in_channels
        channels = []
        for i in range(num_levels):
            ch_out = base_channels * (2 ** i)
            channels.append(ch_out)
            self.encoders.append(ConvBlock(ch_in, ch_out))
            self.pools.append(nn.MaxPool2d(2))
            ch_in = ch_out

        # Bottleneck
        bottleneck_ch = base_channels * (2 ** num_levels)
        self.bottleneck = ConvBlock(ch_in, bottleneck_ch)

        # Decoder
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        ch_in = bottleneck_ch
        for i in range(num_levels - 1, -1, -1):
            ch_out = channels[i]
            self.upconvs.append(
                nn.ConvTranspose2d(ch_in, ch_out, kernel_size=2, stride=2)
            )
            self.decoders.append(ConvBlock(ch_out * 2, ch_out))  # *2 for skip concat
            ch_in = ch_out

        # Output: single channel logit
        self.head = nn.Conv2d(channels[0], 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder path
        skip_connections = []
        for encoder, pool in zip(self.encoders, self.pools):
            x = encoder(x)
            skip_connections.append(x)
            x = pool(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder path
        for upconv, decoder, skip in zip(
            self.upconvs, self.decoders, reversed(skip_connections)
        ):
            x = upconv(x)
            # Handle size mismatch from odd dimensions
            if x.shape != skip.shape:
                x = nn.functional.interpolate(
                    x, size=skip.shape[2:], mode="bilinear", align_corners=False
                )
            x = torch.cat([x, skip], dim=1)
            x = decoder(x)

        return self.head(x)


def count_parameters(model: nn.Module) -> int:
    """Count total and trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick test
    model = UNet(in_channels=2, base_channels=32, num_levels=4)
    print(f"U-Net parameters: {count_parameters(model):,}")

    # Test forward pass with dummy data
    x = torch.randn(1, 2, 256, 256)
    y = model(x)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {y.shape}")
    assert y.shape == (1, 1, 256, 256), f"Unexpected output shape: {y.shape}"
    print("Forward pass OK")

    # Estimate memory
    param_mb = sum(p.nelement() * p.element_size() for p in model.parameters()) / 1e6
    print(f"Parameter memory: {param_mb:.1f} MB")
