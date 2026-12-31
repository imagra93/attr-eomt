"""INT8 for the linear layers of the ViT blocks, in the engines that TensorRT runs (:meth:`eomt.EoMT.compile`).

:func:`measure` takes the range of the input of those layers from a few photos without labels, once: a checkpoint keeps it
(``int8``), and :meth:`eomt.EoMT.slim` measures it. :func:`rounded` makes the copy of the model that an engine is built from.

What TensorRT runs in integers has one step for the whole input of a layer and one for each of its outputs in the weights. A few
channels of a ViT's tokens are hundreds of times the others, which one step would lose: each channel is divided first by a
factor of its own, that the layer multiplies its weights by (SmoothQuant). The factors stay in the layer: with those of an
attention's output taken into its values, TensorRT rounds before the product with them, and an L takes 1.6 ms more on an RTX 3090.
"""

from __future__ import annotations

import functools

import torch

from ..model import Bridge
from .fast import _split, fused

#: The layers, by the module of a ViT block that reads their input: the queries, keys and values are one layer in an engine.
INPUTS = {"qkv": "attention.q_proj", "out": "attention.out_proj", "fc1": "mlp.fc1", "fc2": "mlp.fc2"}
#: What a channel's factor is taken from: from 0, its weights alone, which it leaves all as large, to 1, its inputs alone. The step
#: of a layer's input is one for thousands of channels and that of its weights one for each output, so the inputs need it more.
SHARE = 0.75


@torch.no_grad()
def measure(model: torch.nn.Module, batches, amp) -> dict[str, torch.Tensor]:
    """The largest value of each input channel of those layers, over all the tokens of ``batches`` of photos: ``{"<block>.<layer>":
    (channels,)}``. ``amp``: the autocast to run in."""
    largest, hooks = {}, []
    for i, block in enumerate(model.eomt.layers):
        for part, path in INPUTS.items() if not isinstance(block, Bridge) else ():
            def keep(module, args, key=f"{i}.{part}"):
                top = args[0].flatten(0, -2).abs().amax(0).float()
                largest[key] = torch.maximum(largest[key], top) if key in largest else top

            hooks.append(block.get_submodule(path).register_forward_pre_hook(keep))
    try:
        for x in batches:
            with amp():
                model(x)
    finally:
        for hook in hooks:
            hook.remove()
    return {key: top.cpu() for key, top in largest.items()}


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
    """``linear`` in INT8, by the largest value of each channel of its input: ``largest`` ``(inputs,)``."""

    def __init__(self, linear: torch.nn.Linear, largest: torch.Tensor):
        super().__init__()
        largest = largest.to(linear.weight).clamp(min=1e-6)
        factor = largest ** SHARE / linear.weight.abs().amax(0).clamp(min=1e-6) ** (1 - SHARE)
        step = (factor * (largest / factor).amax() / 127).clamp(min=2 ** -15)  # float16 holds what it divides by
        weight = linear.weight * step
        steps = weight.abs().amax(1).clamp(min=1e-12) / 127
        self.register_buffer("scale", (1 / step).half())
        self.register_buffer("weight", (weight / steps[:, None]).round().to(torch.int8).T.contiguous())
        self.register_buffer("steps", steps)  # float32: float16 has no room for them
        self.register_buffer("bias", linear.bias.half())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear8(x * self.scale, self.weight, self.steps, self.bias)


@torch.no_grad()
def rounded(model: torch.nn.Module) -> torch.nn.Module:
    """A copy of ``model`` (:func:`eomt.engine.fast.fused`) for inference, in float16, with those layers in INT8 by the ranges of
    its checkpoint."""
    net, largest, int8 = fused(model), model.meta["int8"], []
    for i, block in enumerate(net.eomt.layers):
        if not isinstance(block, Bridge):
            att, mlp = block.attention, block.mlp
            int8.append((att, mlp, [Linear8(linear, largest[f"{i}.{part}"]) for part, linear in
                                    (("qkv", att.joint), ("out", att.out_proj), ("fc1", mlp.fc1), ("fc2", mlp.fc2))]))
    net.half()
    for att, mlp, (joint, out, fc1, fc2) in int8:  # after: the steps stay in float32
        att.joint, att.qkv, att.out_proj, mlp.fc1, mlp.fc2 = joint, functools.partial(_split, joint), out, fc1, fc2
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
