"""Shared coercion helpers for assembler call arguments.

Kept in its own module so :mod:`element_assembler`, :mod:`node_assembler` and
:mod:`mixed_assembler` can share it without an import cycle.
"""
from typing import Mapping, Optional

import torch

__all__ = ["normalize_scalar_data"]


def normalize_scalar_data(
    scalar_data: Optional[Mapping[str, object]],
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
):
    """Coerce ``scalar_data`` values to 0-d tensors **without leaving the graph**.

    ``torch.tensor(v)`` copy-constructs, which detaches ``v`` from the autograd
    graph: a learnable material constant passed through ``scalar_data`` would
    silently receive no gradient. :func:`torch.as_tensor` is a no-op for a tensor
    that already has the right dtype/device and preserves ``grad_fn``, so only
    genuine Python scalars get wrapped.

    Parameters
    ----------
    scalar_data : Mapping[str, tensor or number], optional
        Global scalars keyed by the ``forward`` parameter name. ``None`` yields
        an empty dict.
    dtype, device : optional
        Applied to values that are *not* already tensors, so a Python ``float``
        lands in the assembler's precision instead of the global default. An
        existing tensor is passed through untouched — silently casting it could
        drop precision or break the graph, so a mismatch is the caller's to fix.

    Returns
    -------
    dict[str, torch.Tensor]
    """
    if not scalar_data:
        return {}
    out = {}
    for key, value in scalar_data.items():
        if isinstance(value, torch.Tensor):
            out[key] = value
        else:
            out[key] = torch.as_tensor(value, dtype=dtype, device=device)
    return out
