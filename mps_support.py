"""MPS для вещественных слоёв; комплексное ядро/FFT S4 — на CPU с autograd."""
from types import MethodType

import torch
import torch.nn.functional as F


def contiguous_conv_gradients(module):
    """Обход ошибки MPS Conv1d backward после transpose; математика не меняется."""
    def hook(layer, inputs, output):
        if output.requires_grad:
            output.register_hook(lambda grad: grad.contiguous())
    for layer in module.modules():
        if isinstance(layer, torch.nn.Conv1d):
            layer.register_forward_hook(hook)


def s4_mixed_forward(self, u, state=None, rate=1.0, lengths=None, **kwargs):
    # Только реально используемая в проекте конфигурация авторской S4.
    if state is not None or lengths is not None or self.gate is not None or self.bottleneck is not None or self.hyper:
        raise NotImplementedError("MPS bridge поддерживает обычную свёрточную S4 без state/gate/hyper")
    if not self.transposed:
        u = u.transpose(-1, -2)
    length = u.shape[-1]
    kernel_length = length if self.L is None else min(length, round(self.L / rate))
    k, _ = self.kernel(L=kernel_length, rate=rate, state=None)
    if self.bidirectional:
        k0, k1 = k.chunk(2, dim=0)
        k = F.pad(k0, (0, length)) + F.pad(k1.flip(-1), (length, 0))
    k_f = torch.fft.rfft(k, n=kernel_length + length)
    u_f = torch.fft.rfft(u.to("cpu"), n=kernel_length + length)
    y = torch.fft.irfft(u_f[:, None] * k_f[None], n=kernel_length + length)[..., :length]
    y = y.to(u.device) + u[:, None] * self.D[None, :, :, None]
    y = y.flatten(1, 2)
    y = self.dropout(self.activation(y))
    if not self.transposed:
        y = y.transpose(-1, -2)
    return self.output_linear(y), None


def enable_mps_s4_bridge(net):
    from tsflow.arch.s4 import S4
    count = 0
    for module in net.modules():
        if isinstance(module, S4):
            module.kernel.to("cpu")
            module.forward = MethodType(s4_mixed_forward, module)
            count += 1
    net.sample = MethodType(mixed_euler_sample, net)
    return count


@torch.no_grad()
def mixed_euler_sample(self, noise, features=None, observation=None, observation_mask=None, guidance_scale=0):
    # NeuralODE конкатенирует параметры и не поддерживает несколько устройств.
    # Здесь тот же фиксированный метод Эйлера, без изменения поля скоростей.
    if self.solver != "euler":
        raise NotImplementedError("MPS bridge реализует solver=euler")
    x = noise.to(self.device)
    if self.num_steps == 0:
        return x
    times = torch.linspace(0, 1, self.num_steps + 1, device=x.device)
    field = self.get_vf(features, observation, observation_mask, guidance_scale)
    for left, right in zip(times[:-1], times[1:]):
        x = x + (right - left) * field(left, x, {})
    return x
