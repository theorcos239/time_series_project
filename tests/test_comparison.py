import os

import numpy as np
import pandas as pd
import pytest
import torch

from data import restrict_history, checkpoint_validation
from settings import comparison_config
from model import ForecastModel


def test_fixed_history_matches_all_model_contexts():
    for dataset in ["electricity", "exchange", "kddcup", "m4", "solar", "traffic", "uber", "wiki"]:
        c = comparison_config(dataset)
        assert c["model"]["context_length"] == 240
        assert c["model"]["prior_params"]["context_freqs"] * c["model"]["prediction_length"] == 240
        assert not c["model"]["use_lags"]
        assert c["model"]["normalization"] == "mean"
        assert c["evaluation"]["limit"] is None
        assert c["train_series_limit"] is None


def test_history_cap_preserves_labels_dates_and_aligned_features():
    entry = {"target": np.arange(600), "start": pd.Period("2020-01-01", freq="h"),
             "time_feat": np.arange(624)[None, :], "observed_values": np.ones(600)}
    cut = restrict_history([entry], 240, 24)[0]
    assert len(cut["target"]) == 264
    np.testing.assert_array_equal(cut["target"][-24:], entry["target"][-24:])
    assert cut["start"] + len(cut["target"]) == entry["start"] + len(entry["target"])
    np.testing.assert_array_equal(cut["time_feat"][0, :264], cut["target"])
    assert len(cut["observed_values"]) == 264
    c = comparison_config("electricity")
    chosen = checkpoint_validation(list(range(1000)), c)
    assert len(chosen) == 128 and chosen[0] == 0 and chosen[-1] == 999


@pytest.mark.skipif(not torch.backends.mps.is_available() or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "1",
                    reason="Нужен Apple GPU и включённый MPS fallback")
def test_mps_bridge_matches_cpu_outputs_and_gradients():
    torch.manual_seed(23)
    cpu = ForecastModel(comparison_config("electricity"))
    batch = {"past_target": torch.rand(2, 240), "past_observed_values": torch.ones(2, 240),
             "future_target": torch.rand(2, 24), "mean": torch.ones(2, 1)}
    y, z, _, _, _, features = cpu.net._extract_features(batch)
    t = torch.full((2, 1, 1), .4)
    x = .4 * y + .6 * z
    expected = cpu.net.backbone(t, x, features)
    expected.square().mean().backward()
    gpu = ForecastModel(comparison_config("electricity", device="mps"))
    gpu.net.load_state_dict(cpu.net.state_dict())
    actual = gpu.net.backbone(t.to("mps"), x.to("mps"), features.to("mps"))
    actual.square().mean().backward()
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-3, atol=2e-4)
    for (name, p), (_, q) in zip(cpu.net.backbone.named_parameters(), gpu.net.backbone.named_parameters()):
        if p.grad is not None:
            assert torch.isfinite(q.grad).all(), name
            torch.testing.assert_close(q.grad.cpu(), p.grad, rtol=5e-3, atol=2e-4, msg=name)
    assert next(gpu.net.backbone.parameters()).device.type == "mps"
    cpu.net.use_ema = gpu.net.use_ema = False
    cpu.net.num_steps = gpu.net.num_steps = 4
    expected_sample = cpu.net.sample(z, features)
    actual_sample = gpu.net.sample(z.to("mps"), features.to("mps"))
    torch.testing.assert_close(actual_sample.cpu(), expected_sample, rtol=2e-3, atol=2e-4)
