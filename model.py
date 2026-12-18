"""Небольшая оболочка над авторской S4-моделью; архитектура остаётся исходной."""

import copy
import subprocess
import sys

import torch
import torch.nn.functional as F

from settings import ROOT, AUTHOR_COMMIT

AUTHOR = ROOT / "author_code"
if not (AUTHOR / "tsflow").is_dir():
    raise RuntimeError("Сначала запусти python setup_author.py")
actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=AUTHOR, text=True).strip()
if actual != AUTHOR_COMMIT:
    raise RuntimeError(f"Ожидался авторский commit {AUTHOR_COMMIT}, найден {actual}")
sys.path.insert(0, str(AUTHOR))

# В опубликованном commit есть импорт отсутствующего multivariate-класса.
# Одномерная ветка его не вызывает. Заглушка чинит импорт, не подменяя модель.
import tsflow.arch.backbones as backbones  # noqa: E402


class MissingMultivariateBackbone:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("Multivariate backbone отсутствует в авторском commit")


if not hasattr(backbones, "BackboneModelMultivariate"):
    backbones.BackboneModelMultivariate = MissingMultivariateBackbone

from tsflow.model import TSFlowCond, TSFlowPS  # noqa: E402


class ForecastModel:
    def __init__(self, config):
        self.config = copy.deepcopy(config)
        self.conditional = config["mode"] == "conditional"
        params = copy.deepcopy(config["model"])
        if not self.conditional:
            params.update(iterations=config["prior_iterations"], alpha=0.005,
                          noise_level=0.5, guidance_scale=config["guidance_grid"][0])
        cls = TSFlowCond if self.conditional else TSFlowPS
        self.net = cls(**params).to(config["device"])
        if config["device"] == "mps":
            from mps_support import enable_mps_s4_bridge
            enable_mps_s4_bridge(self.net)

    def loss(self, batch):
        """Авторская функция потерь без привязки к Lightning Trainer."""
        net = self.net
        if self.conditional:
            y, z, _, _, _, features = net._extract_features(batch)
        else:
            y, _, _ = net._extract_features(batch)
            z = net.q0(y.shape[0]).to(net.device).unsqueeze(-1)
            if net.matching == "ot":
                z, y, _ = net.ot_sampler.sample_plan(z, y - 1, replace=False)
            features = None
        t = torch.rand((len(y), 1), device=net.device)
        base_loss = net.p_losses(y, z, t, features)
        rounds = self.config.get("rollout_rounds", 0)
        if not rounds:
            return base_loss
        if not self.conditional:
            raise ValueError("Rollout-эксперимент предусмотрен для conditional")

        # Наша гипотеза, НЕ обучение из статьи. Отсекаем граф прошлых шагов.
        # До t=1 не доходим: иначе деление на оставшееся время неустойчиво.
        with torch.no_grad():
            t = torch.rand((len(y), 1, 1), device=net.device) * 0.5
            x, _ = net.forward_path(y, z, t)
        losses = [base_loss]
        dt = 0.4 / rounds
        for _ in range(rounds):
            with torch.no_grad():
                x = (x + dt * net.backbone(t, x, features)).detach()
                t = t + dt
                target = (y - x) / (1 - t)
            losses.append(F.mse_loss(net.backbone(t, x, features), target))
        return torch.stack(losses).mean()

    def predict(self, batch, samples=100, steps=32, guidance=None):
        net = self.net
        net.eval()
        net.num_samples = samples
        net.num_steps = steps
        if guidance is not None:
            net.guidance_scale = guidance
        # PS использует градиенты по входу для conditional prior sampling.
        with torch.set_grad_enabled(not self.conditional):
            result = net(batch["past_target"], batch["past_observed_values"], batch["mean"])
        return result.detach().cpu().numpy()

    @torch.no_grad()
    def generate(self, count, steps, batch_size=64):
        if self.conditional:
            raise ValueError("Для генерации целых рядов нужна unconditional-модель")
        self.net.eval()
        self.net.num_steps = steps
        chunks = []
        for start in range(0, count, batch_size):
            chunks.append(self.net.sample_n(min(batch_size, count - start)).squeeze(-1))
        return torch.cat(chunks).numpy()

    @torch.no_grad()
    def trajectory(self, batch, steps=32):
        """Сохраняем один путь Эйлера для рисунка, вместе с исходным GP prior."""
        if not self.conditional:
            raise ValueError("Здесь рисуется условный flow")
        net = self.net
        net.eval()
        _, z, _, loc, scale, features = net._extract_features(batch)
        x = z + net.sigmax * torch.randn_like(z)
        field = net.get_vf(features)
        states = [(x * scale + loc).cpu()]
        for i in range(steps):
            x = x + field(torch.tensor(i / steps, device=net.device), x, {}) / steps
            states.append((x * scale + loc).cpu())
        return torch.stack(states).squeeze(-1).numpy()
