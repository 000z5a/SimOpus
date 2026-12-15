"""Geometry-only stencils for an opt-in, estimated cached-prefill residual.

This never qualifies a cost or constructs a measured key. Callers retain the
original qualified full shapes and enforce source/role compatibility first.
"""

from fractions import Fraction
from functools import lru_cache
from itertools import combinations
import json

from simopus.utils.serialization import canonical_json_bytes

UNIFORM_PREFILL_CALIBRATION = "qualified_uniform_prefill_residual_v1"


@lru_cache(maxsize=512)
def uniform_cached_prefill_domain(query):
    """Return (B, per-request P, per-request Q) and exact remaining conditions.

    Only uniform eager cached target prefill is supported. Codec2/3 encode the
    same unpadded prefill work; codec3 adds the B>8 domain. Sampling, including
    future output budget, stays exact. Mixed batches and decode never enter.
    """
    native = query.native_input
    if query.segment_kind != "prefill_target" or native.phase != "prefill":
        return None
    requests = native.requests
    pairs = {(r.prefix_len, r.extend_len) for r in requests}
    if len(pairs) != 1:
        return None
    prefix, amount = next(iter(pairs))
    if prefix <= 0 or amount <= 0:
        return None
    shape = query.to_shape()
    batch = len(requests)
    if shape["exec_mode"] != "eager" or shape["num_tokens"] != batch * amount:
        return None
    variant = json.loads(query.module_variant)
    if variant["schema_version"] not in (2, 3):
        return None
    value = variant["native_forward_input"]
    groups = value["groups"]
    if len(groups) != 1 or value["attention_dp_size"] != 1:
        return None
    recipes = value["sampling_recipe"]["per_attention_dp"][0]
    if len(recipes) != batch or any(r != recipes[0] for r in recipes):
        return None
    # Keep the full remaining conditions. These reductions define only this
    # explicit analytic assumption; they never modify the original query/key.
    variant["schema_version"] = "uniform_unpadded_prefill_codec2_or_3"
    groups[0]["requests"] = []
    value["sampling_recipe"]["per_attention_dp"] = [[recipes[0]]]
    shape.pop("module_variant")
    shape.pop("batch_size")
    shape.pop("prefix_len")
    shape.pop("num_tokens")
    return (batch, prefix, amount), canonical_json_bytes((shape, variant))


def _simplex_weights(vertices, target):
    """Exact affine solve, rejecting rank deficiency and negative weights."""
    size = len(vertices)
    matrix = [
        [Fraction(vertex[axis]) for vertex in vertices] + [Fraction(target[axis])]
        for axis in range(3)
    ] + [[Fraction(1)] * size + [Fraction(1)]]
    row = 0
    for column in range(size):
        pivot = next((i for i in range(row, 4) if matrix[i][column]), None)
        if pivot is None:
            return None
        matrix[row], matrix[pivot] = matrix[pivot], matrix[row]
        scale = matrix[row][column]
        matrix[row] = [value / scale for value in matrix[row]]
        for i in range(4):
            if i != row and matrix[i][column]:
                scale = matrix[i][column]
                matrix[i] = [a - scale * b for a, b in zip(matrix[i], matrix[row])]
        row += 1
    if any(all(v == 0 for v in line[:-1]) and line[-1] for line in matrix):
        return None
    weights = tuple(matrix[i][-1] for i in range(size))
    if any(weight < 0 for weight in weights):
        return None
    return weights


@lru_cache(maxsize=256)
def uniform_prefill_stencil(coordinates, target):
    """Choose at most four convex vertices using geometry alone; never extrapolate.

    Prefer the smallest support, then batch/new-work/prefix proximity, with
    lexicographic coordinates as the deterministic tie break. No latency,
    reference error, source-key order or mutable input enters this cache.
    """
    ordered = sorted(
        set(coordinates),
        key=lambda point: (
            abs(point[0] - target[0]),
            abs(point[2] - target[2]),
            abs(point[1] - target[1]),
            point,
        ),
    )
    for size in range(1, min(4, len(ordered)) + 1):
        for vertices in combinations(ordered, size):
            weights = _simplex_weights(vertices, target)
            if weights is not None:
                return tuple(
                    (point, weight)
                    for point, weight in zip(vertices, weights)
                    if weight
                )
    return None
