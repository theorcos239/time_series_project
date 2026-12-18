import numpy as np
import torch

from settings import make_config
from model import ForecastModel

torch.set_num_threads(2)


def make_batch(model):
    n = max(model.net.context_length + max(model.net.lags_seq), model.net.prior_context_length)
    return {"past_target": torch.rand(2, n), "past_observed_values": torch.ones(2, n),
            "future_target": torch.rand(2, model.net.prediction_length),
            "mean": torch.ones(2, 1)}


def test_loss_backward_and_no_future_leak_at_inference():
    model = ForecastModel(make_config(smoke=True))
    batch = make_batch(model)
    loss = model.loss(batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.net.backbone.parameters())
    torch.manual_seed(10)
    a = model.predict(batch, samples=2, steps=2)
    batch["future_target"][:] = 1e6
    torch.manual_seed(10)
    b = model.predict(batch, samples=2, steps=2)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (2, 2, 24)


def test_rollout_loss_has_finite_gradients():
    config = make_config(smoke=True)
    config["rollout_rounds"] = 2
    model = ForecastModel(config)
    loss = model.loss(make_batch(model))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.net.parameters() if p.grad is not None)


def test_unconditional_prior_matches_generated_length():
    for dataset in ["electricity", "kddcup", "exchange"]:
        model = ForecastModel(make_config(dataset, mode="unconditional", smoke=True))
        assert model.net.q0(2).shape[1] == model.net.context_length + model.net.prediction_length
