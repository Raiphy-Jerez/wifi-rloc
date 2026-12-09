"""Packet encoder for the two synthetic transfer checkpoints."""
from pathlib import Path

import numpy as np
import torch
from torch import nn


class PacketEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.packet = nn.Sequential(nn.Linear(18, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU())
        self.anchor = nn.Sequential(nn.Linear(36, 32), nn.SiLU(), nn.Linear(32, 16),
                                    nn.LayerNorm(16), nn.SiLU())
        self.range = nn.Linear(16, 1)
        self.fuse = nn.Sequential(nn.Linear(72, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU())
        self.xy = nn.Linear(24, 2)

    def forward(self, window, anchors):
        mask = window[..., -1:]
        count = mask.sum(1).clamp_min(1)
        packet = self.packet(window[..., :18])
        mean = (packet * mask).sum(1) / count
        std = ((packet.square() * mask).sum(1) / count - mean.square()).clamp_min(1e-6).sqrt()
        power = window[..., :1]
        level = (power * mask).sum(1) / count
        spread = ((power.square() * mask).sum(1) / count - level.square()).clamp_min(1e-6).sqrt()
        high = power.masked_fill(mask == 0, -20).amax(1)
        embedding = self.anchor(torch.cat([mean, std, level, high, spread, count / 40], -1))
        center = anchors.mean(1, keepdim=True)
        fused = self.fuse(torch.cat([embedding, (anchors - center) / 10], -1).flatten(1))
        xy = self.xy(fused) * 10 + center[:, 0]
        ranges = nn.functional.softplus(self.range(embedding)[..., 0]) * 10
        return xy, ranges, embedding, torch.cat([level, high, spread], -1)


def load_packet_encoder(seed):
    if seed not in (31, 73):
        raise ValueError("Choose seed 31 or 73")
    model = PacketEncoder()
    path = Path(__file__).resolve().parent / "weights" / f"packet_{seed}.npz"
    with np.load(path, allow_pickle=False) as data:
        state = {k: torch.from_numpy(data[k]) for k in data.files}
    if any(t.dtype != torch.float32 or not t.isfinite().all() for t in state.values()):
        raise ValueError("Invalid packet encoder weights")
    model.load_state_dict(state, strict=True)
    return model.eval()
