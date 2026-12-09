"""Version 2 RF localizer with optional stored context for archived checkpoints."""

import torch
from torch import nn
import torch.nn.functional as F
from common.rf_features.features import FEATURES, META, SENSORS

RF_WIDTH = 16
EMBED = 21
MODEL_VERSION = 2


class Causal(nn.Conv1d):
    def forward(self, x):
        return super().forward(
            F.pad(x, (self.dilation[0] * (self.kernel_size[0] - 1), 0))
        )


def last_anchor_state(meta, mask):
    t = mask.shape[-1]
    index = (
        (torch.arange(t, device=mask.device)[None, None, :] * mask)
        .max(-1)
        .values.long()
    )
    last = meta.gather(
        2, index[..., None, None].expand(-1, -1, 1, meta.shape[-1])
    ).squeeze(2)
    age = (t - 1 - index).float() * 0.025 + last[..., 37] * 0.025
    return last[..., 5:7] * 20 + last[..., 8:10] * 10 * age[..., None]


def solve_geometry(coords, ranges, weights):
    # Centered weighted least squares, with a second robustly reweighted solve.
    def solve(w):
        center = (w[..., None] * coords).sum(1)
        a = coords - center[:, None, :]
        value = (a.square().sum(-1) - ranges.square()) * 0.5
        value = value - (w * value).sum(1, keepdim=True)
        xx = (w * a[..., 0].square()).sum(1)
        yy = (w * a[..., 1].square()).sum(1)
        xy = (w * a[..., 0] * a[..., 1]).sum(1)
        reg = 1e-4 * (xx + yy) + 1e-3
        xx = xx + reg
        yy = yy + reg
        bx = (w * a[..., 0] * value).sum(1)
        by = (w * a[..., 1] * value).sum(1)
        det = (xx * yy - xy.square()).clamp_min(1e-8)
        return center + torch.stack(
            [(yy * bx - xy * by) / det, (xx * by - xy * bx) / det], -1
        )

    p = solve(weights)
    residual = (torch.linalg.vector_norm(p[:, None, :] - coords, dim=-1) - ranges).abs()
    w = weights / (1 + residual / 3)
    w = w / w.sum(-1, keepdim=True).clamp_min(1e-8)
    return solve(w), w


class Localizer(nn.Module):
    version = MODEL_VERSION

    def __init__(self, rf_only=True):
        super().__init__()
        self.rf_only = rf_only
        self.freq1 = nn.Conv1d(FEATURES, 8, 3, padding=1)
        self.freq2 = nn.Conv1d(8, 8, 3, padding=1)
        self.embed = nn.Linear(64 + META, RF_WIDTH)
        self.time = nn.ModuleList(
            [Causal(RF_WIDTH, RF_WIDTH, 2, dilation=d) for d in (1, 2, 4, 8)]
        )
        self.quality = nn.Linear(RF_WIDTH, 1)
        self.range = nn.Linear(RF_WIDTH, 1)
        self.sensor1 = nn.Linear(SENSORS, 8)
        self.sensor_time = nn.ModuleList(
            [Causal(8, 8, 2, dilation=d) for d in (1, 2, 4, 8)]
        )
        self.head1 = nn.Linear(28, 32)
        self.head2 = nn.Linear(32, 6)
        nn.init.zeros_(self.head2.weight)
        nn.init.zeros_(self.head2.bias)
        nn.init.normal_(self.range.weight, std=0.005)
        nn.init.zeros_(self.range.bias)
        self.register_buffer("feature_mean", torch.zeros(FEATURES))
        self.register_buffer("feature_scale", torch.ones(FEATURES))

    def encode(self, rf, meta):
        shape = rf.shape[:-2]
        x = ((rf - self.feature_mean) / self.feature_scale).reshape(-1, 2, 64, FEATURES)
        order = torch.cat(
            [torch.arange(32, 64, device=x.device), torch.arange(32, device=x.device)]
        )
        x = x[:, :, order, :].reshape(-1, 64, FEATURES)
        valid = x[..., 17].clamp(0, 1)
        x = F.relu(self.freq1(x.transpose(1, 2)))
        x = F.relu(self.freq2(x)).transpose(1, 2)
        pooled = (x.reshape(-1, 4, 16, 8) * valid.reshape(-1, 4, 16, 1)).sum(
            2
        ) / valid.reshape(-1, 4, 16, 1).sum(2).clamp_min(1)
        pooled = pooled.reshape(-1, 64)
        learned = F.relu(
            self.embed(torch.cat([pooled, meta.reshape(-1, META)], -1))
        ).reshape(*shape, RF_WIDTH)
        # State tail stays explicit so missing latest packets cannot turn coordinates into zero.
        return torch.cat(
            [learned, meta[..., 5:7], meta[..., 8:10], meta[..., 37:38]], -1
        )

    def forward_encoded(self, e, mask, sensor):
        b, a, t, d = e.shape
        x = (
            (e[..., :RF_WIDTH] * mask[..., None])
            .reshape(b * a, t, RF_WIDTH)
            .transpose(1, 2)
        )
        for layer in self.time:
            x = F.relu(layer(x) + x)
        x = x[:, :, -1].reshape(b, a, RF_WIDTH)
        available = mask.any(-1)
        logits = self.quality(x).squeeze(-1) + torch.log(mask.sum(-1).clamp_min(1) / t)
        logits = logits.masked_fill(~available, -1e9)
        weights = torch.softmax(logits, -1) * available
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        ranges = F.softplus(self.range(x).squeeze(-1)) * 20
        idx = (
            (torch.arange(t, device=e.device)[None, None, :] * mask)
            .max(-1)
            .values.long()
        )
        state = e.gather(2, idx[..., None, None].expand(-1, -1, 1, EMBED)).squeeze(2)
        age = (t - 1 - idx).float() * 0.025 + state[..., 20] * 0.025
        coords = state[..., 16:18] * 20 + state[..., 18:20] * 10 * age[..., None]
        geo, weights = solve_geometry(coords, ranges, weights)
        pooled = (x * weights[..., None]).sum(1)
        if self.rf_only:
            sensor = torch.zeros_like(sensor)
        s = F.relu(self.sensor1(sensor)).transpose(1, 2)
        for layer in self.sensor_time:
            s = F.relu(layer(s) + s)
        s = s[:, :, -1]
        residual = (
            torch.linalg.vector_norm(geo[:, None, :] - coords, dim=-1) - ranges
        ).abs()
        quality = torch.stack(
            [(weights * residual).sum(-1) / 10, available.sum(-1) / 8], -1
        )
        z = self.head2(
            F.relu(self.head1(torch.cat([pooled, s, geo / 20, quality], -1)))
        )
        sigma = F.softplus(z[:, 4:].clamp(-6, 6)) * 2 + 0.02
        return (
            torch.cat([geo + z[:, :2] * 5, z[:, 2:4] * 5, sigma], -1),
            weights,
            ranges,
        )

    def forward(self, rf, meta, mask, sensor):
        return self.forward_encoded(self.encode(rf, meta), mask, sensor)


def loss_fn(pred, target, aux, meta, mask):
    pos = F.smooth_l1_loss(pred[:, :2], target[:, :2])
    vel = F.smooth_l1_loss(pred[:, 2:4], target[:, 2:4])
    nll = (
        0.5 * ((pred[:, :2] - target[:, :2]) / pred[:, 4:]).square()
        + torch.log(pred[:, 4:])
    ).mean()
    coords = last_anchor_state(meta, mask)
    true_range = torch.linalg.vector_norm(coords - target[:, None, :2], dim=-1)
    valid = mask.any(-1)
    den = valid.sum().clamp_min(1)
    range_loss = (
        F.smooth_l1_loss(aux, true_range, reduction="none") * valid
    ).sum() / den
    consistency = (
        F.smooth_l1_loss(
            torch.linalg.vector_norm(coords - pred[:, None, :2], dim=-1),
            aux,
            reduction="none",
        )
        * valid
    ).sum() / den
    return pos + 0.3 * vel + 0.1 * nll + 0.2 * range_loss + 0.05 * consistency
