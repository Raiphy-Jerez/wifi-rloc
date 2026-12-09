"""Shared frequency encoder, causal TCN, masked quality pooling, sensor TCN."""

import torch
from torch import nn
import torch.nn.functional as F

FEATURES, META, SENSORS = 14, 37, 33


class Causal(nn.Conv1d):
    def forward(self, x):
        return super().forward(
            F.pad(x, (self.dilation[0] * (self.kernel_size[0] - 1), 0))
        )


class LegacyLocalizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.freq1 = nn.Conv1d(FEATURES, 8, 3, padding=1)
        self.freq2 = nn.Conv1d(8, 8, 3, padding=1)
        self.embed = nn.Linear(8 + META, 16)
        self.time1 = Causal(16, 16, 3, dilation=1)
        self.time2 = Causal(16, 16, 3, dilation=2)
        self.quality = nn.Linear(16, 1)
        self.range = nn.Linear(16, 1)
        self.sensor1 = nn.Linear(SENSORS, 8)
        self.sensor_time = Causal(8, 8, 3, dilation=2)
        self.head1 = nn.Linear(24, 32)
        self.head2 = nn.Linear(32, 6)
        self.register_buffer("feature_mean", torch.zeros(FEATURES))
        self.register_buffer("feature_scale", torch.ones(FEATURES))

    def encode(self, rf, meta):
        shape = rf.shape[:-2]
        x = (
            ((rf - self.feature_mean) / self.feature_scale)
            .reshape(-1, 128, FEATURES)
            .transpose(1, 2)
        )
        x = F.relu(self.freq1(x))
        x = F.relu(self.freq2(x)).mean(-1)
        return F.relu(self.embed(torch.cat([x, meta.reshape(-1, META)], -1))).reshape(
            *shape, 16
        )

    def forward_encoded(self, e, mask, sensor):
        b, a, t, d = e.shape
        x = (e * mask[..., None]).reshape(b * a, t, d).transpose(1, 2)
        x = F.relu(self.time1(x))
        x = F.relu(self.time2(x))[:, :, -1].reshape(b, a, 16)
        available = mask.any(-1)
        logits = self.quality(x).squeeze(-1).masked_fill(~available, -1e9)
        weights = torch.softmax(logits, -1) * available
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        pooled = (x * weights[..., None]).sum(1)
        s = F.relu(self.sensor1(sensor)).transpose(1, 2)
        s = F.relu(self.sensor_time(s))[:, :, -1]
        z = self.head2(F.relu(self.head1(torch.cat([pooled, s], -1))))
        # Meter outputs; bounded log sigma prevents unbounded variance inflation.
        sigma = F.softplus(z[:, 4:].clamp(-6, 5)) + 0.02
        return (
            torch.cat([z[:, :4], sigma], -1),
            weights,
            F.softplus(self.range(x).squeeze(-1)) * 20,
        )

    def forward(self, rf, meta, mask, sensor):
        return self.forward_encoded(self.encode(rf, meta), mask, sensor)


def loss_fn(pred, target, aux, meta, mask):
    pos = F.smooth_l1_loss(pred[:, :2], target[:, :2])
    vel = F.smooth_l1_loss(pred[:, 2:4], target[:, 2:4])
    # Gaussian position NLL with mandatory robust position loss. Sigma is a standard deviation.
    nll = (
        0.5 * ((pred[:, :2] - target[:, :2]) / pred[:, 4:]).square()
        + torch.log(pred[:, 4:])
    ).mean()
    coords = meta[:, :, -1, 5:7] * 20
    true_range = ((coords - target[:, None, :2]) ** 2).sum(-1).clamp_min(1e-6).sqrt()
    valid = mask.any(-1)
    r = (
        F.smooth_l1_loss(aux, true_range, reduction="none") * valid
    ).sum() / valid.sum().clamp_min(1)
    return pos + 0.3 * vel + 0.15 * nll + 0.05 * r
