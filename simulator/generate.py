"""Generate passive RF episodes with position and velocity labels.

Simulated orientation affects radio propagation only. Archived multimodal
episodes can be replayed from their saved arrays.
"""

from pathlib import Path
import argparse, json
import yaml
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .trajectory import trajectory
from .rf_channel import RFEnvironment
from common.protocol.records import Beacon
from common.rf_features.features import metadata


def episode(seed, frames=240, site=None, kind=None, difficulty="full", config=None):
    rng = np.random.default_rng(seed)
    config = config or yaml.safe_load(
        Path("config/simulation_defaults.yaml").read_text()
    )
    assert (
        config["frame_rate"] == 40
        and config["history"] == 16
        and config["sample_rate"] == 800
    )
    kind = kind or rng.choice(config["trajectories"])
    site = site or json.loads(Path("config/site_config.json").read_text())
    tr = trajectory(
        rng,
        (frames + 1) / 40,
        dt=1 / 800,
        kind=kind,
        altitude_range=config["altitude_m"],
    )
    env = RFEnvironment(rng, site["anchors"], difficulty=difficulty, config=config)
    raw = np.zeros((frames, 8, 384), np.int8)
    length = np.zeros((frames, 8), np.uint16)
    meta = np.zeros((frames, 8, 38), np.float32)
    mask = np.zeros((frames, 8), bool)
    target = np.zeros((frames, 4), np.float32)
    for t in range(frames):
        idx = t * 20 + 16
        target[t] = np.r_[tr["xy"][idx], tr["velocity"][idx]]
        for a in range(len(site["anchors"])):
            j = t * 20 + round(site["slot_us"][a] / 1250)
            pos = np.r_[tr["xy"][j], tr["altitude"]]
            ch = site["channels"][t % len(site["channels"])]
            qi, rssi, noise, ok = env.channel(a, pos, tr["rpy"][j], ch, t / 40)
            if not ok:
                continue
            raw[t, a, : len(qi)] = qi
            length[t, a] = len(qi)
            mask[t, a] = True
            bad = bool(rng.random() < 0.3)
            b = Beacon(
                a,
                position=tuple(env.anchors[a]),
                frame=t,
                channel=ch,
                coordinate_frame=site["coordinate_frame_id"],
                scheduled_us=t * 25000 + site["slot_us"][a],
                flags=3,
                uncertainty=(0.0, 0.0, 0.0),
            )
            if bad:
                raw[t, a, :4] = rng.integers(-128, 128, 4, dtype=np.int8)
            m = dict(
                channel=ch,
                rssi=rssi,
                noise=noise,
                csi_length=len(qi),
                packet_length=159,
                mcs=0,
                sig_mode=1,
                first_invalid=bad,
            )
            meta[t, a] = metadata(b, m)
    return dict(
        raw=raw,
        length=length,
        meta=meta,
        mask=mask,
        rf_only=np.array(True),
        target=target,
        feature_version=np.array(2),
        difficulty=np.array(difficulty),
        channel=np.asarray(site["channels"])[np.arange(frames) % len(site["channels"])],
        utc_us=np.arange(frames, dtype=np.int64) * 25000 + 20000,
        truth_source=np.full(frames, "SIMULATED"),
        truth_accuracy=np.zeros((frames, 2), np.float32),
        seed=np.array(seed),
        kind=np.array(tr["kind"]),
        environment=np.array(env.kind),
    )


def _generate_one(job):
    i, seed, frames, difficulty, config, out = job
    e = episode(seed, frames, difficulty=difficulty, config=config)
    np.savez_compressed(
        Path(out) / f"session_{i:04d}.npz",
        **e,
        session=np.array(f"sim_rf_{seed}_{difficulty}"),
        trajectory=np.array(f"sim_rf_{seed}_{difficulty}"),
    )
    return f"episode {i + 1}: {e['kind']}, {e['environment']}, {difficulty}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="artifacts/sim")
    p.add_argument("--episodes", type=int, default=12)
    p.add_argument("--frames", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument(
        "--difficulty", choices=["clean", "ground", "moderate", "full"], default="full"
    )
    p.add_argument("--config", default="config/simulation_defaults.yaml")
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    frames = a.frames or cfg["frames_per_episode"]
    seed = cfg["seed"] if a.seed is None else a.seed
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (i, seed + i, frames, a.difficulty, cfg, str(out)) for i in range(a.episodes)
    ]
    if a.workers == 1:
        for job in jobs:
            print(_generate_one(job), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for message in pool.map(_generate_one, jobs):
                print(message, flush=True)
    (out / "manifest.json").write_text(
        json.dumps(
            {
                **vars(a),
                "rf_only": True,
                "effective_config": cfg,
                "effective_frames": frames,
                "effective_seed": seed,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
