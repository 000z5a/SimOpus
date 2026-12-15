"""Interpolation primitives for performance-table lookups."""

from __future__ import annotations

from bisect import bisect_left


def bracket_1d_linear(
    sorted_keys: list[int | float], target: float
) -> tuple[int | float, int | float, float]:
    """
    Return ``(x0, x1, w)`` for linear interpolation between ``table[x0]`` and ``table[x1]``.

    ``w`` is the blend weight toward ``x1`` (0 at ``x0``, 1 at ``x1``). A key of the grid
    is its own bracket (``x0 == x1``, ``w == 0``). When ``target`` is outside
    ``[min, max]``, clamps to the nearer endpoint (``x0 == x1``, ``w == 0``).
    """
    if not sorted_keys:
        raise KeyError("empty interpolation grid")
    if len(sorted_keys) == 1:
        x0 = sorted_keys[0]
        return x0, x0, 0.0
    lo = sorted_keys[0]
    hi = sorted_keys[-1]
    float_target = float(target)
    if float_target <= float(lo):
        return lo, lo, 0.0
    if float_target >= float(hi):
        return hi, hi, 0.0
    pos = bisect_left(sorted_keys, target)
    x0, x1 = sorted_keys[pos - 1], sorted_keys[pos]
    if x1 == x0 or x1 == target:
        return x1, x1, 0.0
    w = (float_target - float(x0)) / (float(x1) - float(x0))
    return x0, x1, w


def bracket_1d_linear_extrapolate(
    sorted_keys: list[int | float], target: float
) -> tuple[int | float, int | float, float]:
    """
    Bracket ``target`` for linear interpolation, allowing extrapolation beyond grid ends.

    Below ``min(keys)`` uses ``(keys[0], keys[1])``; above ``max(keys)`` uses
    ``(keys[-2], keys[-1])``. Between two keys it matches :func:`bracket_1d_linear`;
    a key of the grid stays bracketed with a neighbour.
    """
    if not sorted_keys:
        raise KeyError("empty interpolation grid")
    if len(sorted_keys) == 1:
        x0 = sorted_keys[0]
        return x0, x0, 0.0
    lo = sorted_keys[0]
    hi = sorted_keys[-1]
    float_target = float(target)
    if float_target <= float(lo):
        x1 = sorted_keys[1]
        weight = (float_target - float(lo)) / (float(x1) - float(lo))
        return lo, x1, weight
    if float_target >= float(hi):
        x0 = sorted_keys[-2]
        weight = (float_target - float(x0)) / (float(hi) - float(x0))
        return x0, hi, weight
    pos = bisect_left(sorted_keys, target)
    x0, x1 = sorted_keys[pos - 1], sorted_keys[pos]
    if x1 == x0:
        return x0, x0, 0.0
    w = (float_target - float(x0)) / (float(x1) - float(x0))
    return x0, x1, w


def interp_1d_linear_extrapolate(
    sorted_keys: list[int | float], table: dict, target: float
) -> float:
    """Interpolate linearly and extend the end segments beyond the sampled range."""
    x0, x1, w = bracket_1d_linear_extrapolate(sorted_keys, target)
    v0 = float(table[x0])
    if x1 == x0:
        return v0
    v1 = float(table[x1])
    return (1.0 - w) * v0 + w * v1


def interp_1d_linear(
    sorted_keys: list[int | float], table: dict, target: float
) -> float:
    """
    Linear interpolation on a 1D sorted grid (clamped outside the grid).

    ``table`` maps each grid key to a scalar (e.g. latency ms). Keys not in ``table``
    are not used except via ``sorted_keys`` ordering; callers should pass consistent keys.
    """
    x0, x1, w = bracket_1d_linear(sorted_keys, target)
    v0 = float(table[x0])
    if x1 == x0:
        return v0
    v1 = float(table[x1])
    return (1.0 - w) * v0 + w * v1


def interp_1d_nearest(
    sorted_keys: list[int | float], table: dict, target: float
) -> float:
    """
    Nearest-neighbor lookup on a 1D sorted grid.

    Used when an exact shape key is missing but a nearby silicon point exists.

    Args:
        sorted_keys: Ascending grid coordinates (e.g. batch sizes ``[1, 128, 256]``).
        table: Maps each key to a scalar (e.g. latency ms).
        target: Requested coordinate.

    Returns:
        Value at the closest grid point.

    Raises:
        KeyError: If ``sorted_keys`` is empty.

    Example:
        Input::

            keys = [128, 256]
            table = {128: 1.0, 256: 2.0}
            interp_1d_nearest(keys, table, 200)

        Output::

            2.0   # 256 is closer to 200 than 128
    """
    if not sorted_keys:
        raise KeyError("empty interpolation grid")
    if target in table:
        return float(table[target])
    if target <= sorted_keys[0]:
        return float(table[sorted_keys[0]])
    if target >= sorted_keys[-1]:
        return float(table[sorted_keys[-1]])
    best = sorted_keys[0]
    best_dist = abs(target - best)
    for key in sorted_keys[1:]:
        dist = abs(target - key)
        if dist < best_dist:
            best = key
            best_dist = dist
    return float(table[best])
