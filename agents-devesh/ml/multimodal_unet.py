"""Multimodal (Sentinel-1 + Sentinel-2) U-Net configuration.

Re-uses the unchanged :class:`unet.UNet` architecture; only the number of input
channels differs. The Sentinel-1 baseline (``in_channels=2``) and its
checkpoints are left untouched.

Optional warm start (``init_from_s1_checkpoint``): copies every S1 weight and,
for the first convolution, copies the VV/VH filters and zero-initialises the
filters of the new optical channels, so the initial network reproduces the S1
model's function exactly. This is off by default so the controlled comparison
trains both models from scratch with identical settings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from multimodal_dataset import channel_names
from unet import UNet

FIRST_CONV_KEY = "encoders.0.block.0.weight"


@dataclass
class MultimodalUNetConfig:
    include_s2_validity_channel: bool = True
    base_channels: int = 32
    num_levels: int = 4
    channels: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.channels:
            self.channels = channel_names(self.include_s2_validity_channel)

    @property
    def in_channels(self) -> int:
        return len(self.channels)

    def to_dict(self) -> dict:
        return asdict(self)


def build_multimodal_unet(config: MultimodalUNetConfig) -> UNet:
    return UNet(in_channels=config.in_channels, base_channels=config.base_channels,
                num_levels=config.num_levels)


def init_from_s1_checkpoint(model: UNet, checkpoint_path: str | Path) -> dict:
    """Warm-start a multimodal U-Net from a 2-channel S1 checkpoint (in place)."""
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    s1_state = ckpt["model_state_dict"]
    state = model.state_dict()
    if s1_state.keys() != state.keys():
        raise ValueError("S1 checkpoint architecture does not match the multimodal U-Net")
    for key, value in s1_state.items():
        if key == FIRST_CONV_KEY:
            new = torch.zeros_like(state[key])
            new[:, : value.shape[1]] = value  # VV, VH filters; optical filters start at 0
            state[key] = new
        else:
            if value.shape != state[key].shape:
                raise ValueError(f"Shape mismatch for {key}: {value.shape} vs {state[key].shape}")
            state[key] = value
    model.load_state_dict(state)
    return {"source_checkpoint": str(checkpoint_path), "source_epoch": ckpt.get("epoch")}
