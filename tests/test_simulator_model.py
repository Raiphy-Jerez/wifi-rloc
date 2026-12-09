import json
import numpy as np
import torch
from simulator.rf_channel import direct, frequencies, RFEnvironment, C
from simulator.generate import episode
from training.model import Localizer, loss_fn
from training.export import export, equivalence


def test_rf_physics():
    f = frequencies(1)
    a = direct(2, f)
    b = direct(4, f)
    assert np.mean(abs(b) ** 2) < np.mean(abs(a) ** 2)
    delta = 0.012
    expected = np.exp(-2j * np.pi * f * delta / C)
    np.testing.assert_allclose(
        direct(2 + delta, f) / a, expected * (2 / (2 + delta)), atol=1e-10
    )
    assert np.all(frequencies(2) - frequencies(1) == 5e6)
    env = RFEnvironment(np.random.default_rng(1), [[0, 0, 0]] * 4)
    p = np.array([4, 6, 2])
    ori = [0.1, 0.2, 0.3]
    a = env.channel(0, p, ori, 1, corrupt=False, ground=False, multipath=False)[0]
    b = env.channel(0, p, ori, 1, corrupt=False, ground=True, multipath=True)[0]
    assert np.any(a != b)


def test_determinism_and_orientation():
    a = episode(72, 18)
    b = episode(72, 18)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    assert a["raw"].shape == (18, 8, 384)
    assert a["rf_only"].item() is True
    assert {"sensor", "sensor_mask", "yaw"}.isdisjoint(a)
    assert a["mask"].any() and np.isfinite(a["target"]).all()
    np.testing.assert_array_equal(a["length"] > 0, a["mask"])
    assert not a["raw"][~a["mask"]].any() and not a["meta"][~a["mask"]].any()


def test_orientation_changes_radio_propagation():
    def response(orientation):
        env = RFEnvironment(np.random.default_rng(7), [[0, 0, 0]])
        return env.channel(0, np.array([4., 6., 2.]), orientation, 1, corrupt=False)

    a = response([0, 0, 0])
    b = response([0.9, 0.3, 1.2])
    assert not np.array_equal(a[0], b[0]) or a[1] != b[1]


def test_fusion(bridge):
    assert bridge.fusion_checks()


def test_training_smoke_and_export(tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(123)
    m = Localizer()
    rng = np.random.default_rng(3)
    rf = torch.from_numpy(rng.normal(size=(2, 8, 16, 128, 18)).astype(np.float32))
    meta = torch.zeros(2, 8, 16, 38)
    mask = torch.ones(2, 8, 16)
    sensor = torch.zeros(2, 16, 40)
    target = torch.ones(2, 4)
    opt = torch.optim.Adam(m.parameters(), lr=0.005)
    before = m.head2.weight.detach().clone()
    for i in range(2):
        p, w, r = m(rf, meta, mask, sensor)
        loss = loss_fn(p, target, r, meta, mask)
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert not torch.equal(before, m.head2.weight)
    assert (p[:, 4:] > 0).all()
    assert m.rf_only
    with torch.no_grad():
        a = m(rf, meta, mask, sensor)
        b = m(rf, meta, mask, torch.full_like(sensor, float("nan")))
        for left, right in zip(a, b):
            torch.testing.assert_close(left, right)
    header = tmp_path / "model.h"
    export(m.eval(), header)
    result = equivalence(m, 4, header=header)
    assert result["max_abs_error"] < 2e-5


def test_anchor_permutation_and_missing():
    torch.set_num_threads(2)
    torch.manual_seed(5)
    m = Localizer().eval()
    e = torch.randn(1, 8, 16, 21)
    s = torch.randn(1, 16, 40)
    mask = torch.ones(1, 8, 16)
    idx = torch.tensor([5, 2, 0, 7, 4, 1, 6, 3])
    with torch.no_grad():
        a, w, _ = m.forward_encoded(e, mask, s)
        b, v, _ = m.forward_encoded(e[:, idx], mask[:, idx], s)
        z, zw, _ = m.forward_encoded(e, mask * 0, s)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(w[:, idx], v)
    assert torch.isfinite(z).all() and not zw.any()


def test_freeze_unfreeze_checkpoint_provenance(tmp_path):
    from torch.utils.data import TensorDataset
    from training.pretrain import run, seed_all

    seed_all(17)
    m = Localizer()
    before = m.freq1.weight.detach().clone()
    rf = torch.randn(2, 8, 16, 128, 18)
    meta = torch.zeros(2, 8, 16, 38)
    mask = torch.ones(2, 8, 16)
    sensor = torch.zeros(2, 16, 40)
    target = torch.ones(2, 4)
    d = TensorDataset(rf, meta, mask, sensor, target)
    run(
        m,
        d,
        d,
        2,
        0.001,
        tmp_path,
        17,
        freeze_epochs=1,
        provenance={"scope": "test fixture only"},
    )
    assert m.freq1.weight.requires_grad and not torch.equal(before, m.freq1.weight)
    ck = torch.load(tmp_path / "best.pt", weights_only=False)
    assert (
        ck["seed"] == 17
        and "sha256" in ck["source_state"]
        and ck["normalization"]
    )


def test_archived_multimodal_model_uses_all_sixteen_frames():
    m = Localizer(rf_only=False)
    with torch.no_grad():
        for parameter in m.parameters():
            parameter.fill_(0.015)
    e = torch.ones(1, 4, 16, 21, requires_grad=True)
    sensor = torch.ones(1, 16, 40, requires_grad=True)
    mask = torch.ones(1, 4, 16)
    pred, _, ranges = m.forward_encoded(e, mask, sensor)
    (pred.sum() + ranges.sum()).backward()
    assert (e.grad[0, :, :, :16].abs().sum((0, 2)) > 0).all()
    assert (sensor.grad[0].abs().sum(-1) > 0).all()


def test_geometry_oracle_ranges_and_missing_states():
    from training.model import solve_geometry, last_anchor_state

    coords = torch.tensor([[[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]]])
    truth = torch.tensor([[7.0, 13.0]])
    ranges = torch.linalg.vector_norm(coords - truth[:, None, :], dim=-1)
    p, w = solve_geometry(coords, ranges, torch.ones(1, 4) / 4)
    torch.testing.assert_close(p, truth, atol=0.002, rtol=0)
    z, zw = solve_geometry(coords, ranges, torch.zeros(1, 4))
    assert torch.isfinite(z).all() and not zw.any()
    meta = torch.zeros(1, 4, 16, 38)
    mask = torch.zeros(1, 4, 16)
    meta[:, :, 8, 5:7] = coords / 20
    mask[:, :, 8] = 1
    torch.testing.assert_close(last_anchor_state(meta, mask), coords)


def test_snr_loss_and_noise_consistency():
    env = RFEnvironment(np.random.default_rng(6), [[0, 0, 0]] * 4)
    near = []
    far = []
    for j in range(100):
        near.append(env.channel(0, np.array([2.0, 2.0, 2.0]), [0, 0, 0], 1, j / 40)[3])
        far.append(
            env.channel(0, np.array([1500.0, 1500.0, 2.0]), [0, 0, 0], 1, j / 40)[3]
        )
    assert sum(near) > sum(far)


def test_training_loss_uses_total_samples_across_batches(tmp_path):
    from torch.utils.data import TensorDataset
    from training.pretrain import run, seed_all

    seed_all(84)
    m = Localizer()
    d = TensorDataset(
        torch.zeros(5, 4, 16, 128, 18),
        torch.zeros(5, 4, 16, 38),
        torch.zeros(5, 4, 16, dtype=torch.bool),
        torch.zeros(5, 16, 40),
        torch.ones(5, 4),
    )
    run(m, d, d, 1, 0.0, tmp_path, batch_size=2)
    row = json.loads((tmp_path / "metrics.json").read_text())[0]
    assert abs(row["train_loss"] - row["val_loss"]) < 1e-6
