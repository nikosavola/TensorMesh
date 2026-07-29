"""Shared coercion helpers for assembler call arguments.

Kept in its own module so :mod:`element_assembler`, :mod:`node_assembler`,
:mod:`facet_assembler` and :mod:`mixed_assembler` can share it without an
import cycle.
"""
import warnings
from typing import Mapping, Optional

import torch

__all__ = ["with_coordinates", "warn_on_precision_loss"]


def with_coordinates(point_data: Optional[Mapping[str, torch.Tensor]],
                     points: torch.Tensor):
    """Return a copy of ``point_data`` carrying the node coordinates as ``"x"``.

    The assemblers expose the physical coordinate to ``forward`` under the name
    ``x``. Writing that key straight into the caller's mapping mutated an
    argument the assembler does not own: a dict reused across assemblers
    accumulated keys, and a user field genuinely named ``x`` was silently
    replaced by the coordinates.

    Parameters
    ----------
    point_data : Mapping[str, torch.Tensor], optional
        Caller-supplied nodal fields. Never modified.
    points : torch.Tensor
        Node coordinates, ``[n_points, D]``.

    Returns
    -------
    dict[str, torch.Tensor]
        A new dict — safe for the caller to mutate further.

    Raises
    ------
    ValueError
        If ``point_data`` already holds an ``"x"`` that is not ``points``,
        which previously discarded the caller's field without a word.
    """
    if not point_data:
        return {"x": points}
    existing = point_data.get("x", None)
    if existing is not None and existing is not points:
        raise ValueError(
            "point_data['x'] is reserved for the node coordinates, which the "
            "assembler supplies itself. Rename the field (e.g. 'x_field') and "
            "refer to the new name in forward()."
        )
    return {**point_data, "x": points}


def warn_on_precision_loss(current: torch.dtype, target: torch.dtype, owner: str):
    """Warn when adopting ``target`` would cost precision relative to ``current``.

    The assemblers cast themselves to the dtype of the ``points`` they are
    handed. That cast is **in place** on an :class:`torch.nn.Module`, and
    ``from_assembler`` shares the geometry modules by reference, so a stray
    float32 call silently downgrades every sibling assembler built from the same
    topology. Upcasting is harmless; losing precision is what deserves a word.
    """
    if current == target:
        return
    try:
        loses_precision = torch.finfo(target).bits < torch.finfo(current).bits
    except TypeError:                       # non-floating dtype: nothing to say
        return
    if loses_precision:
        warnings.warn(
            f"{owner} is being cast from {current} to {target} to match the "
            f"'points' argument, which loses precision. Assemblers built with "
            f"from_assembler share their geometry buffers, so this affects every "
            f"sibling assembler too. Cast the points (or the assembler) "
            f"explicitly to silence this.",
            UserWarning, stacklevel=3,
        )
