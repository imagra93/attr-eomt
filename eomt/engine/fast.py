"""``EoMT.compile("torch")``: the same answers sooner, with PyTorch alone.

:func:`install` makes a copy of the model for inference (:func:`fused`), whole in float16 on a GPU: under autocast every pass
casts the weights again and keeps the norms and the sums in float32. The copy's blocks go through ``torch.compile`` where it
works, and the model's ``forward`` runs the copy. The model's own weights stay as they are, so what is saved or trained from it
does not change.
"""

from __future__ import annotations

import copy
import functools
import weakref

import torch

from .._log import LOG
from ..device import compile_error
from ..model import Layer, QueryCrossAttention
from .predict import warm_up
from .tensorrt import MAX_GAP, MAX_MASK_GAP, _gaps, _rounded, _within


def _fold(linear: torch.nn.Linear, scale) -> torch.nn.Identity:
    """A :class:`~eomt.model.LayerScale` multiplied into the linear layer before it."""
    linear.weight.mul_(scale.lambda1[:, None])
    linear.bias.mul_(scale.lambda1)
    return torch.nn.Identity()


@torch.no_grad()
def fused(model: torch.nn.Module) -> torch.nn.Module:
    """A copy of ``model`` in float32, for inference alone, that computes the same with fewer operations: the layer scales inside
    the linear layers before them, and the queries, keys and values of each ViT block out of one product."""
    m = copy.deepcopy(model).float().eval().requires_grad_(False)
    m.__dict__.pop("forward", None)  # that of a compiled model
    for mod in list(m.modules()):
        if isinstance(mod, QueryCrossAttention):
            mod.layer_scale = _fold(mod.out_proj, mod.layer_scale)
        elif isinstance(mod, Layer):
            att = mod.attention
            mod.layer_scale1, mod.layer_scale2 = _fold(att.out_proj, mod.layer_scale1), _fold(mod.mlp.fc2, mod.layer_scale2)
            parts = att.q_proj, att.k_proj, att.v_proj
            joint = torch.nn.Linear(att.embed_dim, 3 * att.embed_dim, device="meta")
            joint.weight, joint.bias = (torch.nn.Parameter(torch.cat([getattr(p, k) for p in parts]), requires_grad=False)
                                        for k in ("weight", "bias"))
            att.q_proj = att.k_proj = att.v_proj = None
            att.joint, att.qkv = joint, functools.partial(_split, joint)
    return m


def _split(joint: torch.nn.Linear, hidden_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return joint(hidden_states).chunk(3, dim=-1)


def install(model: torch.nn.Module, shapes) -> dict:
    """Run ``model``'s inference passes through its :func:`fused` copy, in float16 on a GPU, whatever the ``amp`` of the call; a
    model in training mode runs as it is. The copy's blocks go through ``torch.compile``, whose graphs for ``shapes``
    (:func:`eomt.engine.tensorrt.plan`) are built now. The copy is checked against float32 first, on a seeded probe, as a
    TensorRT engine is (:func:`eomt.engine.tensorrt.install`): one that strays, or overflows, is not used.

    Returns the ``passes`` run and the seconds they took, ``build_s`` (:func:`eomt.engine.predict.warm_up`), with the gaps."""
    device = next(model.parameters()).device
    fast, dtype = fused(model), torch.float32
    if device.type == "cuda":  # a CPU has no kernels for it, or slower ones
        fast, dtype = fast.half(), torch.float16
    seed = torch.Generator().manual_seed(0)
    probe = torch.randn(1, 3, *shapes[0].hw, generator=seed).to(device)
    with torch.no_grad(), torch.autocast(device.type, enabled=False):
        gaps = _gaps(model(probe), fast(probe.to(dtype)))
    if not _within(gaps, MAX_GAP, MAX_MASK_GAP):  # NaN: neither
        LOG.warning(f"[compile] the float16 copy strays from the model ({_rounded(gaps)}): the model runs as before")
        return {"passes": [], "build_s": 0.0, **_rounded(gaps)}
    e = fast.eomt
    for part in filter(None, (e.embeddings, getattr(e, "bank", None))):  # once per input shape: they do not depend on the photo
        part.positions = functools.lru_cache(maxsize=16)(part.positions)
    error = compile_error(device)
    if error is None:
        fast.compile_blocks()
    else:
        LOG.warning(f"[compile] torch.compile does not work here ({error}): the copy runs without it")
    plain, whole = type(model).forward, weakref.ref(model)

    def low(x):
        """``x``, a tensor or a list of them, in the copy's precision; anything else as it is."""
        if isinstance(x, (list, tuple)):
            return type(x)(low(v) for v in x)
        return x.to(dtype) if torch.is_tensor(x) and x.is_floating_point() else x

    def forward(pixel_values, *args, **kw):
        net = whole()
        if net.training:
            return plain(net, pixel_values, *args, **kw)
        with torch.autocast(device.type, enabled=False):
            return fast(low(pixel_values), *low(args), **{k: low(v) for k, v in kw.items()})

    model.forward = forward
    return {**warm_up(model, shapes), **_rounded(gaps)}
