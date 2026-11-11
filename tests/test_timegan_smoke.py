"""
Smoke tests for the real TimeGAN (skipped automatically when PyTorch is not installed).
They run in seconds on CPU and guard against the failures seen in review: a backward pass
through weights already modified by an optimiser step, generator gradients leaking into the
autoencoder, a mis-scaled Loss_G, and ignored conditions.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.timegan import TimeGAN, set_seed  # noqa: E402

T, D = 8, 4


def _data(n=256, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, T, D)).astype(np.float32)
    y = (rng.random(n) < 0.3).astype(np.float32)
    x[y == 1, :, 0] = np.clip(x[y == 1, :, 0] + 0.4, 0, 1)
    return x, y


def _model(cond_dim=1, seed=0, **kw):
    return TimeGAN(feature_dim=D, seq_len=T, hidden_dim=8, num_layers=2, cond_dim=cond_dim,
                   seed=seed, device=torch.device("cpu"), **kw)


def _fit(model, x, y=None, joint=2):
    return model.fit(x, y, batch_size=64, pretrain_epochs=1, joint_epochs=joint, verbose_every=100)


def test_fit_runs_without_autograd_errors_and_history_is_complete():
    x, y = _data()
    hist = _fit(_model(), x, y)
    for key in ("e_loss", "s_loss", "g_loss", "g_loss_u", "g_loss_s", "g_loss_v",
                "d_loss", "d_real_prob", "d_fake_prob", "d_update_frac", "g_grad_norm"):
        assert key in hist and np.isfinite(hist[key]).all(), key
    assert len(hist["g_loss"]) == 2 and len(hist["e_loss"]) == 1


def test_logged_generator_loss_equals_sum_of_its_components():
    x, y = _data()
    hist = _fit(_model(), x, y)
    for total, u, s, v in zip(hist["g_loss"], hist["g_loss_u"], hist["g_loss_s"], hist["g_loss_v"]):
        assert total == pytest.approx(u + s + v, rel=1e-4)


def test_unconditional_model_fits_and_samples():
    x, _ = _data()
    model = _model(cond_dim=0)
    _fit(model, x, None)
    s = model.sample(10)
    assert s.shape == (10, T, D) and np.isfinite(s).all()
    assert s.min() >= 0.0 and s.max() <= 1.0     # sigmoid output matches the [0, 1] data scaling


def test_conditional_sampling_shapes_and_class_counts():
    x, y = _data()
    model = _model()
    _fit(model, x, y)
    assert model.sample(7, condition=1.0).shape == (7, T, D)
    xs, ys = model.generate_balanced(30, 10, seed=0)
    assert xs.shape == (40, T, D) and int(ys.sum()) == 10 and int((ys == 0).sum()) == 30
    big = model.sample(20, condition=np.zeros(20), chunk_size=8)     # chunked sampling
    assert big.shape == (20, T, D)


def test_conditional_model_requires_labels():
    x, y = _data()
    model = _model()
    with pytest.raises(ValueError):
        model.fit(x, None, batch_size=64, pretrain_epochs=1, joint_epochs=1)
    _fit(model, x, y)
    with pytest.raises(ValueError):
        model.sample(5)                                              # no condition given
    with pytest.raises(ValueError):
        model.sample(5, condition=np.zeros(3))                       # wrong length


def test_bad_data_shape_is_rejected():
    model = _model(cond_dim=0)
    with pytest.raises(ValueError):
        model.fit(np.zeros((64, T + 1, D), dtype=np.float32), None, batch_size=32)


def test_same_seed_gives_identical_training():
    x, y = _data()
    h1 = _fit(_model(seed=5), x, y)
    h2 = _fit(_model(seed=5), x, y)
    np.testing.assert_allclose(h1["g_loss"], h2["g_loss"], rtol=1e-5)


def test_save_and_load_roundtrip(tmp_path):
    x, y = _data()
    model = _model()
    _fit(model, x, y)
    path = str(tmp_path / "gan.pt")
    model.save(path)
    loaded = TimeGAN.load(path, device=torch.device("cpu"))
    assert loaded.cond_dim == 1 and loaded.hidden_dim == 8
    set_seed(1)
    a = model.sample(5, condition=1.0)
    set_seed(1)
    b = loaded.sample(5, condition=1.0)
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def test_diagnostics_returns_probabilities():
    x, y = _data()
    model = _model()
    _fit(model, x, y)
    d = model.diagnostics(x, y, n=64)
    assert 0.0 <= d["d_real_prob"] <= 1.0 and 0.0 <= d["d_fake_prob"] <= 1.0
    assert d["latent_std_real"] >= 0 and d["latent_std_fake"] >= 0


def _step_data(n=256, seed=0):
    x, y = _data(n, seed)
    steps = np.zeros((n, T), dtype=np.float32)
    rng = np.random.default_rng(seed + 1)
    for i in np.flatnonzero(y == 1):
        steps[i, rng.integers(0, T)] = 1.0
    return x, steps


def test_step_conditioned_model_fits_samples_and_roundtrips(tmp_path):
    x, steps = _step_data()
    model = _model(step_cond=True)
    _fit(model, x, steps)
    pool = steps[steps.max(axis=1) > 0]
    xs, ys = model.generate_balanced(20, 10, seed=0, fraud_masks=pool)
    assert xs.shape == (30, T, D) and int(ys.sum()) == 10 and np.isfinite(xs).all()
    with pytest.raises(ValueError):
        model.generate_balanced(5, 5)                                # masks are required
    with pytest.raises(ValueError):
        model.sample(5, condition=1.0)                               # scalar label is not a mask
    path = str(tmp_path / "step.pt")
    model.save(path)
    assert TimeGAN.load(path, device=torch.device("cpu")).step_cond is True
    assert model.diagnostics(x, steps, n=32)["d_real_prob"] >= 0.0


def test_step_cond_requires_cond_dim_one():
    with pytest.raises(ValueError):
        TimeGAN(feature_dim=D, seq_len=T, hidden_dim=8, num_layers=2, cond_dim=0, step_cond=True,
                device=torch.device("cpu"))


def test_fraud_oversampling_runs_and_validates():
    x, y = _data()
    _fit_kw = dict(batch_size=64, pretrain_epochs=1, joint_epochs=1, verbose_every=100)
    hist = _model().fit(x, y, fraud_oversample=0.5, **_fit_kw)
    assert np.isfinite(hist["g_loss"]).all()
    with pytest.raises(ValueError):
        _model().fit(x, y, fraud_oversample=1.5, **_fit_kw)
    with pytest.raises(ValueError):
        _model(cond_dim=0).fit(x, None, fraud_oversample=0.5, **_fit_kw)


def test_pretraining_stops_on_a_plateau():
    assert TimeGAN._plateaued([1.0, 0.5, 0.4, 0.4, 0.399, 0.399], patience=3, tol=0.01)
    assert not TimeGAN._plateaued([1.0, 0.8, 0.6, 0.4, 0.2], patience=3, tol=0.01)
    assert not TimeGAN._plateaued([1.0, 1.0, 1.0], patience=0, tol=0.01)    # disabled
    x, y = _data()
    hist = _model().fit(x, y, batch_size=64, pretrain_epochs=40, joint_epochs=1,
                        pretrain_patience=2, pretrain_tol=0.99, verbose_every=100)
    assert len(hist["e_loss"]) < 40                                          # stopped early


def test_checkpoint_selection_restores_the_best_epoch():
    x, y = _data()
    model = _model()
    scores = iter([0.1, 0.9, 0.2])          # the middle evaluation is the best one
    seen = {}

    def select(m):
        score = next(scores)
        seen[score] = {k: v.clone() for k, v in m.generator.state_dict().items()}
        return score

    hist = model.fit(x, y, batch_size=64, pretrain_epochs=1, joint_epochs=3, verbose_every=100,
                     select_fn=select, select_every=1)
    assert hist["select_epoch"] == [1.0, 2.0, 3.0] and hist["select_score"] == [0.1, 0.9, 0.2]
    assert hist["best_epoch"] == [2.0]
    for k, v in model.generator.state_dict().items():
        assert torch.equal(v, seen[0.9][k])     # weights of epoch 2 are back in the model
    assert model.sample(4, condition=1.0).shape == (4, T, D)


def test_selection_ignores_nan_scores():
    x, y = _data()
    model = _model()
    scores = iter([float("nan"), 0.3])
    hist = model.fit(x, y, batch_size=64, pretrain_epochs=1, joint_epochs=2, verbose_every=100,
                     select_fn=lambda m: next(scores), select_every=1)
    assert hist["best_epoch"] == [2.0]
