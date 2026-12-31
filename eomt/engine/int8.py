"""INT8 for the linear layers of the ViT blocks, in the engines that TensorRT runs (:meth:`eomt.EoMT.compile`).

:func:`measure` takes what those layers need from a few photos without labels, once: a checkpoint keeps it (``int8``), and
:meth:`eomt.EoMT.slim` measures it. :func:`rounded` makes the copy of the model that an engine is built from.

What TensorRT runs in integers has one step for the whole input of a layer and one for each of its outputs in the weights, as many
of them below 0 as above. Rounded like that alone, a ViT's answers would be lost; what :class:`Linear8` does about it costs an
engine hardly any time, as it only changes the numbers that it multiplies by and adds:

- a few channels of the tokens are hundreds of times the others: each is divided by a factor of its own, that the layer multiplies
  its weights by (SmoothQuant). The factors stay in the layer: with those of an attention's output taken into its values,
  TensorRT rounds before the product with them, and an L takes 1.6 ms more on an RTX 3090.
- the middle of a channel's range goes to 0: what leaves a GELU, from -0.17 to several units, would use half of the steps.
- a neuron far larger than the others would set the step of them all: it goes in as several, each with a part of its weights and
  rounded a part of a step apart.
- what the rounding adds to each output on average is taken from its bias.
"""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F

from ..model import Bridge
from .fast import _split, fused

#: What a channel's factor is taken from: from 0, its weights alone, which it leaves all as large, to 1, its inputs alone. The step
#: of a layer's input is one for thousands of channels and that of its weights one for each output, so the inputs need it more.
SHARE = 0.75
#: How many neurons more an MLP gets, for those that go in as several. A multiple of 32: for an L with MLPs of 4,104 neurons
#: TensorRT takes 1.3 ms more than with 4,096 or 4,128 (RTX 3090).
SPLIT = 32


def _layers(net: torch.nn.Module) -> dict[str, torch.nn.Linear]:
    """The linear layers of the ViT blocks of a :func:`~eomt.engine.fast.fused` model, by ``"<block>.<layer>"``."""
    return {f"{i}.{part}": layer for i, block in enumerate(net.eomt.layers) if not isinstance(block, Bridge)
            for part, layer in (("qkv", block.attention.joint), ("out", block.attention.out_proj),
                                ("fc1", block.mlp.fc1), ("fc2", block.mlp.fc2))}


def _in_int8(net: torch.nn.Module, found: dict) -> dict[str, Linear8]:
    """Those layers in INT8, by what is ``found`` of each."""
    return {key: Linear8(layer, *found[key], more=SPLIT * key.endswith("fc2")) for key, layer in _layers(net).items()}


@torch.no_grad()
def measure(model: torch.nn.Module, batches, amp) -> dict[str, tuple[torch.Tensor, ...]]:
    """What :class:`Linear8` needs to know of each of those layers, over all the tokens of ``batches`` (a list) of photos:
    ``{"<block>.<layer>": (low, high, error)}``, the range of each channel of its input and the mean error of each of its outputs.
    ``amp``: the autocast to run in."""
    net, found, dev = fused(model), {}, next(model.parameters()).device

    def run(see) -> None:
        hooks = [layer.register_forward_pre_hook(functools.partial(see, key)) for key, layer in _layers(net).items()]
        try:
            for x in batches:
                with amp():
                    net(x.to(dev))
        finally:
            for hook in hooks:
                hook.remove()

    def widen(key, layer, args) -> None:
        x = args[0].flatten(0, -2).float()
        low, high = found.get(key, (x.new_zeros(()),) * 2)
        found[key] = torch.minimum(low, x.amin(0)), torch.maximum(high, x.amax(0))

    def stray(key, layer, args) -> None:
        x, its = args[0].flatten(0, -2).float(), int8[key]
        with torch.autocast(dev.type, enabled=False):
            error[key] += (its(x[:, its.of]) - F.linear(x, layer.weight, layer.bias)).mean(0) / len(batches)

    run(widen)
    int8, error = _in_int8(net, found), dict.fromkeys(found, 0.0)
    run(stray)
    return {key: tuple(v.cpu() for v in (*found[key], error[key])) for key in found}


@torch.library.custom_op("eomt::linear8", mutates_args=())
def linear8(x: torch.Tensor, weight: torch.Tensor, steps: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """A linear layer in INT8, here in floating point with the same rounding: ``x`` in steps; ``weight`` ``(inputs, outputs)``,
    whole numbers of the ``steps`` of its outputs."""
    x = x.float().round().clamp(-128, 127).to(bias.dtype)
    return x @ (weight * steps).to(bias.dtype) + bias


@linear8.register_fake
def _shape(x, weight, steps, bias):
    return x.new_empty((*x.shape[:-1], weight.shape[1]))


class Linear8(torch.nn.Module):
    """``linear`` in INT8 by what :func:`measure` found of it. ``more``: how many inputs it gets besides its own, which are ``of``
    those: the layer before gives them too (:meth:`give`)."""

    def __init__(self, linear: torch.nn.Linear, low: torch.Tensor, high: torch.Tensor, error: torch.Tensor | float = 0.0,
                 more: int = 0):
        super().__init__()
        weight, low, high = linear.weight, low.to(linear.weight), high.to(linear.weight)
        size, times = (high - low) / 2 * weight.abs().amax(0), torch.ones_like(low)
        for _ in range(more):
            times[(size / times).argmax()] += 1
        of = torch.arange(len(times), device=times.device).repeat_interleave(times.long())
        nth = torch.arange(len(of), device=times.device) - (times.cumsum(0) - times)[of]
        weight, low, high = weight[:, of] / times[of], low[of], high[of]
        half = ((high - low) / 2).clamp(min=1e-6)
        factor = half ** SHARE / weight.abs().amax(0).clamp(min=1e-6) ** (1 - SHARE)
        step = (factor * (half / factor).amax() / 127).clamp(min=2 ** -15)  # float16 holds what it divides by
        # a whole number of steps, as most of a neuron's values are about 0; those of the same one, a part of a step apart
        middle = (((low + high) / 2 / step).round() + 0.5 - (nth + 0.5) / times[of]).half().float()
        weight = weight * step
        steps = weight.abs().amax(1).clamp(min=1e-12) / 127
        weight = (weight / steps[:, None]).round()
        self.of = of
        self.register_buffer("scale", (1 / step).half())
        self.register_buffer("middle", middle.half())
        self.register_buffer("weight", weight.to(torch.int8).T.contiguous())
        self.register_buffer("steps", steps)  # float32: float16 has no room for them
        self.register_buffer("bias", (linear.bias + weight @ middle * steps - torch.as_tensor(error).to(steps)).half())

    def give(self, of: torch.Tensor) -> None:
        """Its outputs are now ``of`` those it had."""
        self.weight, self.steps, self.bias = self.weight[:, of].contiguous(), self.steps[of], self.bias[of]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear8(x * self.scale - self.middle, self.weight, self.steps, self.bias)


@torch.no_grad()
def rounded(model: torch.nn.Module) -> torch.nn.Module:
    """A copy of ``model`` (:func:`eomt.engine.fast.fused`) for inference, in float16, with those layers in INT8 by what its
    checkpoint knows of them."""
    net = fused(model)
    low = _in_int8(net, model.meta["int8"])
    net.half()
    for i, block in enumerate(net.eomt.layers):  # after: the steps stay in float32
        if not isinstance(block, Bridge):
            att, mlp = block.attention, block.mlp
            joint, att.out_proj, mlp.fc1, mlp.fc2 = (low[f"{i}.{part}"] for part in ("qkv", "out", "fc1", "fc2"))
            att.joint, att.qkv = joint, functools.partial(_split, joint)
            mlp.fc1.give(mlp.fc2.of)
    return net


@functools.cache
def teach_tensorrt() -> None:
    """Register how TensorRT runs :func:`linear8`."""
    import numpy as np
    import tensorrt as trt
    from torch_tensorrt.dynamo.conversion import dynamo_tensorrt_converter

    @dynamo_tensorrt_converter(torch.ops.eomt.linear8.default, supports_dynamic_shapes=True)
    def convert(ctx, target, args, kwargs, name):
        x, (weight, steps, bias) = args[0], (np.ascontiguousarray(a.detach().cpu().numpy()) for a in args[1:])
        lead = (1,) * (len(x.shape) - 2)
        arrays = [np.ones((), np.float32), weight.reshape(*lead, *weight.shape), steps, bias.reshape(*lead, 1, -1)]
        ctx.eomt_int8 = [*getattr(ctx, "eomt_int8", []), arrays]  # TensorRT reads them when it builds
        one, weight, steps, bias = (ctx.net.add_constant(a.shape, trt.Weights(a)).get_output(0) for a in arrays)
        x = ctx.net.add_quantize(x, one, trt.DataType.INT8).get_output(0)
        x = ctx.net.add_dequantize(x, one, output_type=trt.DataType.HALF).get_output(0)
        weight = ctx.net.add_dequantize(weight, steps, output_type=trt.DataType.HALF)
        weight.axis = len(lead) + 1  # a step for each output
        as_is = trt.MatrixOperation.NONE
        y = ctx.net.add_matrix_multiply(x, as_is, weight.get_output(0), as_is).get_output(0)
        return ctx.net.add_elementwise(y, bias, trt.ElementWiseOperation.SUM).get_output(0)
