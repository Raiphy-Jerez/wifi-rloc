"""Smooth 2-D translation and full 3-D body orientation, local ENU."""

import numpy as np


def trajectory(rng, duration, dt=0.001, kind=None, altitude_range=(1, 4)):
    t = np.arange(0, duration, dt)
    kind = kind or rng.choice(
        ["hover", "line", "circle", "figure8", "smooth", "stop_reverse"]
    )
    c = rng.uniform(5, 15, 2)
    w = rng.uniform(0.18, 0.8)
    phase = rng.uniform(-np.pi, np.pi)
    r = rng.uniform(2, 6)
    if kind == "hover":
        xy = (
            np.tile(c, (len(t), 1))
            + rng.uniform(0, 0.08) * np.c_[np.sin(w * t), np.cos(w * t)]
        )
    elif kind == "line":
        xy = c + np.outer(np.tanh((t - duration / 2) * w), rng.uniform(-6, 6, 2))
    elif kind == "circle":
        xy = c + r * np.c_[np.cos(w * t + phase), np.sin(w * t + phase)]
    elif kind == "figure8":
        xy = c + r * np.c_[np.sin(w * t + phase), 0.65 * np.sin(2 * w * t + phase)]
    elif kind == "stop_reverse":
        u = np.sin(w * t + phase) ** 3
        xy = c + np.outer(u, rng.uniform(-6, 6, 2))
    else:
        xy = np.tile(c, (len(t), 1))
        for n in range(1, 5):
            xy += (r / n**2) * np.sin(
                t[:, None] * w * n + rng.uniform(-np.pi, np.pi, (1, 2))
            )
    vel = np.gradient(xy, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    behavior = rng.integers(3)
    yaw = (
        np.unwrap(np.arctan2(vel[:, 0], vel[:, 1]))
        if behavior == 0
        else phase + rng.uniform(-0.8, 0.8) * t
        if behavior == 1
        else phase + 0.8 * np.sin(w * t)
    )
    # Rotate desired ENU horizontal acceleration into the yaw-aligned body axes.
    forward = acc[:, 1] * np.cos(yaw) + acc[:, 0] * np.sin(yaw)
    right = -acc[:, 1] * np.sin(yaw) + acc[:, 0] * np.cos(yaw)
    pitch = np.clip(-np.arctan2(forward, 9.80665), -0.5, 0.5)
    roll = np.clip(np.arctan2(right, np.sqrt(9.80665**2 + forward**2)), -0.5, 0.5)
    rpy = np.c_[roll, pitch, yaw]
    z = rng.uniform(*altitude_range)
    return dict(
        t=t,
        xy=xy,
        velocity=vel,
        rpy=rpy,
        altitude=z,
        kind=kind,
    )
