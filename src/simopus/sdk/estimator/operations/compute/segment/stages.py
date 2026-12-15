"""What a segment of a DSpark worker call of DeepSeek V4.1 does: its stages.

The work of a segment is the least the runtime's algorithm does for its forward. It is
counted from the query of the segment and the geometry of the model, by kind of
operator: a segment that runs a network has one stage a kind, any other segment is
one stage. A stage holds the FLOPs of its matrix products by precision and, as vector
FLOPs, one for each elementary operation of its other arithmetic. The
synchronization points of a forward are its collective calls and one host call, in
the segment that begins it. The reference of the count is
``docs/developer/reference/native-segment-costs.md``.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from simopus.sdk.estimator.operations.work import ELEMENT_BYTES, Work
from simopus.sdk.perfdb.dspark_segment import MODEL, NativeSegmentQuery

# The quantities of a workload, in the order it reports them.
_FLOPS = tuple((dtype, f"{dtype}_flops") for dtype in ELEMENT_BYTES)
_QUANTITIES = (
    *(name for _, name in _FLOPS),
    "vector_flops",
    "weight_bytes",
    "kv_bytes",
    "activation_bytes",
    "allocation_bytes",
    "link_bytes",
    "collective_calls",
    "host_calls",
)
_NO_WORK = dict.fromkeys(_QUANTITIES, 0)
# The segments that run a network.
_NETWORK_SEGMENTS = ("decode_proposal", "decode_target", "prefill_target")
# Stored formats of the runtime that no model configuration holds.
_KV_SCALE_BYTES = 8  # the scales and the pad of a KV row beside its values
_FP4_SCALE_BLOCK = 32  # FP4 values that share one scale byte
_FP8_SCALE_BYTES = 4  # the float32 scale of one block of an FP8 weight
_ENGRAM_SCALE_BYTES = 1  # the least a table row holds beside its values
_INT64_BYTES, _INT32_BYTES = 8, 4
# Vector FLOPs of one value, by the reference expressions of the runtime source.
# A value quantized to a block-scaled format: the compare for the largest of its
# block, its scaling and its rounding.
_QUANTIZE = 3
# A rotary value: four multiplies and two adds a pair.
_ROTATE = 3
# An entry of the softmax of an attention: its exponential and its add to the sum.
_SOFTMAX = 2
# An intermediate value of an expert: its SiLU (an exponential, an add and a divide),
# the product with the up value and the clamp.
_ACTIVATE = 5


def segment_geometry() -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the geometry of the model and what the count derives from it.

    The model configuration is read at each call: a caller that counts many segments
    keeps what it returns.
    """
    # Family registration imports the operation factories: the template is imported
    # when the geometry is asked, after the operation classes are.
    from simopus.sdk.estimator.models.umd.templates.deepseek_v41 import (
        build_deepseek_v41_geometry,
    )

    g = build_deepseek_v41_geometry(MODEL)
    ratios = g["compression_ratios_target"]
    # Bounded replay: from its last KV source on, a prefill runs the layers on the
    # last rows of each request only.
    tail = max(g["kv_source_layer_ids"])
    block_rows, block_columns = g["weight_block_size"]
    rotary = g["qk_rope_head_dim"]
    return g, dict(
        # Layers by (ratio, runs on the tail rows in a prefill).
        attention=Counter((ratio, layer >= tail) for layer, ratio in enumerate(ratios)),
        ratios=tuple(sorted({ratio for ratio in ratios if ratio})),
        tail_layers=g["num_layers"] - tail,
        kv_sources=tuple(ratios[layer] for layer in g["kv_source_layer_ids"]),
        index_sources=tuple(
            (ratios[layer], layer >= tail) for layer in g["index_source_layer_ids"]
        ),
        engram=tuple(layer >= tail for layer in g["engram_layer_ids"]),
        capture=tuple(layer >= tail for layer in g["dspark_target_layer_ids"]),
        # The FP8 weight values that share one scale.
        fp8_block=block_rows * block_columns,
        # The bytes of one KV row: FP8 values, BF16 rotary values, scales and pad.
        kv_row=g["head_dim"]
        - rotary
        + ELEMENT_BYTES["bf16"] * rotary
        + _KV_SCALE_BYTES,
        # The vector FLOPs of writing it: its norm, the rotation of its rotary values
        # and the quantization of the others.
        kv_store=_norm(g["head_dim"])
        + _ROTATE * rotary
        + _QUANTIZE * (g["head_dim"] - rotary),
    )


def _norm(values):
    """Return the vector FLOPs of the RMS norm of ``values`` values.

    The squares and their sum, the mean with its epsilon and the reciprocal root, then
    a multiply by the root and one by the weight for each value.

    Example:
        ``_norm(512)`` -> ``2050``
    """
    return 4 * values + 2


def _fp8_bytes(values, block):
    """Return the bytes of ``values`` FP8 weight values with a scale for each ``block`` of them."""
    return values + _FP8_SCALE_BYTES * values // block


def _window_pairs(prefix, rows, window):
    """Return the (query, entry) pairs of ``rows`` queries that follow ``prefix`` entries.

    A query reads the last ``window`` entries up to its own: the query ``i`` of 1 to
    ``rows`` reads ``min(window, prefix + i)`` of them.

    Example:
        ``_window_pairs(126, 3, 128)`` -> ``383``, that is 127 + 128 + 128
    """
    first = min(rows, max(0, window - prefix))
    return first * prefix + first * (first + 1) // 2 + (rows - first) * window


def _group_pairs(first, last, ratio, most):
    """Return the (query, group) pairs of the queries ``first + 1`` to ``last`` of a request.

    The query ``n`` sees the ``floor(n / ratio)`` groups of ``ratio`` tokens behind
    it. The first number counts at most ``most`` of them a query, the second all.

    Example:
        ``_group_pairs(1, 5, 2, 1)`` -> ``(4, 6)``: the queries 2 to 5 see 1, 1, 2 and 2
        groups
    """
    whole, rest = divmod(first, ratio)
    before = ratio * whole * (whole - 1) // 2 + whole * (rest + 1)
    whole, rest = divmod(last, ratio)
    every = ratio * whole * (whole - 1) // 2 + whole * (rest + 1) - before
    full = most * ratio  # from this query on, a query sees `most` groups or more
    if last < full:
        return every, every
    if first >= full:
        return most * (last - first), every
    return ratio * most * (most - 1) // 2 + most * (last - full + 1) - before, every


def _stage(name, **quantities):
    return name, {**_NO_WORK, **quantities}


def segment_stages(
    query: NativeSegmentQuery, geometry: tuple[dict[str, Any], dict[str, Any]]
) -> list[tuple[str, dict[str, Any]]]:
    """Return the stages the work of the segment of ``query`` is counted in.

    ``geometry`` is that of the model (:func:`segment_geometry`). A stage is a
    ``(name, workload)``. A segment that runs a network (the draft forward, the
    target forward of a decode step or of a prefill) has one stage a kind of
    operator, in the order of a layer; any other segment is one stage. Every
    quantity of a workload is an integer but the weight bytes of the expert stage,
    which hold an expected number of routed experts.

    Example:
        the stages of ``decode_proposal``: ``embedding``, ``mixing``,
        ``dense_projection``, ``attention``, ``router``, ``expert``, ``head``,
        ``markov_head``
    """
    native = query.native_input
    runtime = query._runtime_coordinates(native)
    g, layout = geometry
    requests = native.requests
    decode = native.phase == "decode"
    verify_width = g["dspark_block_size"] + 1
    if any(
        r.prefix_len + (verify_width if decode else r.extend_len)
        > g["max_position_embeddings"]
        for r in requests
    ):
        raise ValueError("native analytic request exceeds model context")
    batch = len(requests)
    kind = query.segment_kind
    if kind in _NETWORK_SEGMENTS:
        return _network(query, native, runtime, geometry)
    if kind in ("decode_preamble", "prefill_preamble"):
        planner = runtime.planner
        extent = (
            planner
            if planner is not None
            else max(r.prefix_len + r.extend_len for r in requests)
        )
        return [
            _stage(
                kind,
                activation_bytes=batch * ((extent + 63) // 64) * 8
                + sum(r.extend_len for r in requests) * 32,
                # A forward begins here: the host hands it to the GPU once.
                host_calls=1,
            )
        ]
    if kind in ("decode_accept_commit", "prefill_draft_kv"):
        hidden, draft_layers = g["hidden_size"], g["num_nextn_predict_layers"]
        # A decode step projects every verified row and commits at least one token
        # of a request; a prefill projects and commits the rows the draft captures,
        # the last rows of each request.
        rows = (
            verify_width * batch
            if decode
            else sum(min(r.extend_len, g["sliding_window"]) for r in requests)
        )
        # The projection of the captured layers and the KV projection of each stage.
        projection = hidden * (
            len(g["dspark_target_layer_ids"]) * hidden + draft_layers * g["head_dim"]
        )
        linked = runtime.tp_size > 1
        stored = batch if decode else rows
        return [
            _stage(
                kind,
                fp8_flops=2 * rows * projection,
                # The operands of the two projections and the norm between them, and
                # the commit KV rows.
                vector_flops=rows
                * (
                    _QUANTIZE * (len(g["dspark_target_layer_ids"]) + 1) * hidden
                    + _norm(hidden)
                )
                + stored * draft_layers * layout["kv_store"],
                weight_bytes=_fp8_bytes(projection, layout["fp8_block"]),
                kv_bytes=stored * draft_layers * layout["kv_row"],
                # The accepted lengths, the bonus tokens and the trimmed lengths
                # of a decode step; the next tokens of a prefill.
                link_bytes=linked
                * batch
                * (2 * _INT64_BYTES + _INT32_BYTES if decode else _INT64_BYTES),
                collective_calls=linked * (3 if decode else 1),
            )
        ]
    # Only typed prefill_tail/decode_tail can reach this branch.
    return [_stage(kind, activation_bytes=batch * 16)]


def _request_reads(requests, width, ratios, window, top):
    """Return what the requests of a forward read and write in a layer.

    A decode step runs ``width`` rows a request; a prefill, ``width`` 0, runs the
    new tokens of each. A query reads the last ``window`` entries and at most ``top``
    compressed entries. A span is the rows a layer runs: 0 is every row, 1 the tail
    rows of a prefill. The first result holds, by span, the tokens, the window
    entries read from the cache and the (query, entry) pairs of the window. The
    second holds, for each of ``ratios``, the compressed entries a layer reads at
    least (``selected``), those a KV source writes (``completed``), its pair states
    (``pending``), the index keys an index source reads (``keys``) and, by span, the
    compressed pairs, the scored pairs and the scored pairs a query does not keep
    (``passed``).
    """
    tokens, cached, pairs = [0, 0], [0, 0], [0, 0]
    low = {
        ratio: dict(
            selected=0,
            completed=0,
            pending=0,
            keys=0,
            compressed=[0, 0],
            scored=[0, 0],
            passed=[0, 0],
        )
        for ratio in ratios
    }
    for request in requests:
        prefix = request.prefix_len
        new = width or request.extend_len
        end = prefix + new
        tokens[0] += new
        cached[0] += min(prefix, window - 1)
        pairs[0] += _window_pairs(prefix, new, window)
        starts = (prefix,)  # the tokens before the first query of each span
        if not width:
            tail = min(new, window)
            # A layer on the tail rows holds no entry of the rows before them.
            before = prefix if tail == new else 0
            tokens[1] += tail
            cached[1] += min(before, window - 1)
            pairs[1] += _window_pairs(before, tail, window)
            starts = (prefix, end - tail)
        for ratio, counts in low.items():
            visible = end // ratio
            counts["selected"] += min(top, visible)
            counts["completed"] += visible - prefix // ratio
            counts["pending"] += (prefix % ratio > 0) + (end % ratio > 0)
            # A prefill request that sees no more than the top-k is not scored.
            is_scored = width > 0 or visible > top
            counts["keys"] += is_scored * visible
            for span, first in enumerate(starts):
                most, every = _group_pairs(first, end, ratio, top)
                counts["compressed"][span] += most
                counts["scored"][span] += is_scored * every
                counts["passed"][span] += is_scored * (every - most)
    return (tokens, cached, pairs), low


def _network(query, native, runtime, geometry):
    """Return the stages of the forward of a network segment."""
    g, layout = geometry
    tp = runtime.tp_size
    kind, requests = query.segment_kind, native.requests
    draft, prefill = kind == "decode_proposal", kind == "prefill_target"
    rows = query._num_tokens(native, runtime)
    hidden, streams, dim = g["hidden_size"], g["hc_mult"], g["head_dim"]
    element = ELEMENT_BYTES["bf16"]  # of an activation or an unquantized weight
    heads, vocab = g["num_attention_heads"] // tp, g["vocab_size"] // tp
    kv_row, fp8_block = layout["kv_row"], layout["fp8_block"]
    kv_store, rotary = layout["kv_store"], g["qk_rope_head_dim"]
    linked = tp > 1  # a collective crosses a link only between GPUs
    if draft:
        layers, width = g["num_nextn_predict_layers"], g["dspark_block_size"]
        experts, top_k = g["dspark_num_experts"], g["dspark_num_experts_per_tok"]
        ratios, attention = (), {(0, False): layers}
    else:
        # A verify runs one row more than the draft; a prefill runs its new tokens.
        layers = g["num_layers"]
        width = 0 if prefill else g["dspark_block_size"] + 1
        experts, top_k = g["num_experts"], g["num_experts_per_tok"]
        ratios, attention = layout["ratios"], layout["attention"]

    # Span 0 is every row, span 1 the tail rows of a prefill.
    (tokens, cached, pairs), low = _request_reads(
        requests, width, ratios, g["sliding_window"], g["index_topk"]
    )
    tail_layers = layout["tail_layers"] if prefill else 0
    span_rows = (rows, tokens[1])
    row_layers = (layers - tail_layers) * rows + tail_layers * tokens[1]
    token_layers = (layers - tail_layers) * tokens[0] + tail_layers * tokens[1]

    stages = [
        _stage(
            "embedding",
            weight_bytes=rows * hidden * element // tp,
            activation_bytes=rows * streams * hidden * element,
            # The draft replaces its (batch, width) int64 ids buffer when its
            # device differs or its capacity is too small.
            allocation_bytes=len(requests) * width * _INT64_BYTES
            if draft
            and (
                not runtime.buffer_device_matches
                or runtime.buffer_capacity < len(requests)
            )
            else 0,
            link_bytes=linked * rows * hidden * element,
            collective_calls=linked * 1,
        )
    ]
    if not draft:
        ngram_heads = (g["engram_max_ngram_size"] - 1) * g["engram_n_heads"]
        table_values = ngram_heads * g["engram_head_dim"]
        projection = (streams + 1) * hidden * table_values
        engram_rows = sum(span_rows[tail and prefill] for tail in layout["engram"])
        stages.append(
            _stage(
                "engram",
                fp8_flops=2 * engram_rows * projection,
                # The table rows a GPU dequantizes, the operand of the projection
                # and the gate of each stream: two norms, a dot product, a signed
                # root with a sigmoid, and the gated value added.
                vector_flops=engram_rows
                * (
                    (ngram_heads // tp) * g["engram_head_dim"]
                    + _QUANTIZE * table_values
                    + streams * (9 * hidden + 10)
                ),
                weight_bytes=len(layout["engram"]) * _fp8_bytes(projection, fp8_block)
                + engram_rows
                * (ngram_heads // tp)
                * (g["engram_head_dim"] + _ENGRAM_SCALE_BYTES),
                link_bytes=linked * engram_rows * table_values * element,
                collective_calls=linked * len(layout["engram"]),
            )
        )
    # One stats projection of a hyper-connection; a layer has two of them. The
    # fused form of a target layer passes 4 (streams + 1) rows of the hidden size,
    # the plain form of a draft stage twice as many.
    stats = (2 + streams) * streams * streams * hidden
    passes = (8 if draft else 4) * (streams + 1) * row_layers
    # The rows of each layer the draft captures the mean over the streams of.
    captured = (
        0 if draft else sum(span_rows[tail and prefill] for tail in layout["capture"])
    )
    last_rows = span_rows[tail_layers > 0]
    mixes = (2 + streams) * streams
    combine = (2 * streams - 1) * hidden  # the streams times their weights, added
    connection = (
        combine
        + _norm(hidden)
        # The RMS of the streams and the mixes scaled by it.
        + 2 * streams * hidden
        + 2
        + mixes
        # The split: a scale and a base for each mix, then the iterations, each one
        # normalization of the square matrix that combines the streams.
        + 2 * mixes
        + g["hc_sinkhorn_iters"] * streams * (2 * streams - 1)
        # The post: the sublayer output and every stream, weighted, for each stream.
        + streams * (2 * streams + 1) * hidden
    )
    stages.append(
        _stage(
            "mixing",
            fp32_flops=2 * 2 * row_layers * stats,
            # Two hyper-connections a layer, the first of which takes one stream as
            # it is; the capture means; the final combine with its norm.
            vector_flops=2 * row_layers * connection
            - rows * combine
            + captured * streams * hidden
            + last_rows * (combine + _norm(hidden)),
            weight_bytes=layers * 2 * ELEMENT_BYTES["fp32"] * stats,
            # With the capture means and the final combine, on the rows of the last
            # layer.
            activation_bytes=(passes + streams * captured + (streams + 1) * last_rows)
            * hidden
            * element,
        )
    )
    rank = g["q_lora_rank"]
    dense_fp8 = (
        hidden * (rank + dim)
        + rank * heads * dim
        + (g["o_groups"] // tp) * g["o_lora_rank"] * hidden
    )
    dense_bf16 = heads * dim * g["o_lora_rank"]
    stages.append(
        _stage(
            "dense_projection",
            fp8_flops=2 * row_layers * dense_fp8,
            bf16_flops=2 * row_layers * dense_bf16,
            # The norm of the query latent and the operands of the three FP8
            # products.
            vector_flops=row_layers
            * (
                _norm(rank)
                + _QUANTIZE * (hidden + rank + (g["o_groups"] // tp) * g["o_lora_rank"])
            ),
            weight_bytes=layers
            * (_fp8_bytes(dense_fp8, fp8_block) + element * dense_bf16),
            link_bytes=linked * row_layers * hidden * element,
            collective_calls=linked * layers,
        )
    )
    if not draft:
        index_dim = g["index_head_dim"]
        index_values = g["index_n_heads"] * index_dim
        index_key = index_dim // 2 + index_dim // _FP4_SCALE_BLOCK
        fp4 = fp8 = bf16 = vector = weights = kv = 0
        # An index key or an indexer query: its rotation and its FP4 packing.
        pack = _ROTATE * rotary + _QUANTIZE * index_dim
        for ratio in layout["kv_sources"]:
            # A compressor of pairs projects a score beside the latent.
            latent = dim if ratio == 1 else 2 * dim
            entries = low[ratio]["completed"]
            # An entry written: the pooling of a pair (a softmax over its two scores
            # and the weighted sum, for each value), the KV row and the index key.
            vector += entries * (
                (ratio > 1) * 8 * dim + kv_store + _norm(index_dim) + pack
            )
            bf16 += 2 * rows * hidden * latent + 2 * entries * dim * index_dim
            weights += element * (hidden * latent + (entries > 0) * dim * index_dim)
            kv += entries * (kv_row + index_key)
            kv += low[ratio]["pending"] * 2 * dim * ELEMENT_BYTES["fp32"]
        for ratio, tail in layout["index_sources"]:
            span = tail and prefill
            fp4 += 2 * index_values * low[ratio]["scored"][span]
            # A scored pair: a ReLU and a weight for each head and their sum; one
            # compare for each pair a query does not keep.
            vector += (3 * g["index_n_heads"] - 1) * low[ratio]["scored"][span]
            vector += low[ratio]["passed"][span]
            kv += low[ratio]["keys"] * index_key
            # An indexer projects its rows when a request is scored.
            if low[ratio]["keys"]:
                fp8 += 2 * span_rows[span] * rank * index_values
                bf16 += 2 * span_rows[span] * hidden * g["index_n_heads"]
                vector += span_rows[span] * g["index_n_heads"] * pack
                weights += _fp8_bytes(rank * index_values, fp8_block)
                weights += element * hidden * g["index_n_heads"]
        stages.append(
            _stage(
                "low_ratio_source",
                fp4_flops=fp4,
                fp8_flops=fp8,
                bf16_flops=bf16,
                vector_flops=vector,
                weight_bytes=weights,
                kv_bytes=kv,
            )
        )
    pair_layers = entry_layers = 0
    for (ratio, tail), count in attention.items():
        span = tail and prefill
        pair_layers += count * (
            pairs[span] + (ratio and low[ratio]["compressed"][span])
        )
        # The entries a layer writes, and those its queries read: these, the
        # cached window and the compressed entries.
        entry_layers += count * (
            2 * tokens[span] + cached[span] + (ratio and low[ratio]["selected"])
        )
    stages.append(
        _stage(
            "attention",
            fp8_flops=4 * dim * heads * pair_layers,
            # The KV row of each token, the rotation of the query and of the output
            # in each head, and the softmax of a head over the entries it reads.
            vector_flops=kv_store * token_layers
            + 2 * _ROTATE * rotary * heads * row_layers
            + _SOFTMAX * heads * pair_layers,
            kv_bytes=kv_row * entry_layers,
            activation_bytes=2 * row_layers * heads * dim * element,
        )
    )
    stages.append(
        _stage(
            "router",
            bf16_flops=2 * row_layers * hidden * experts,
            # The score of an expert (a softplus and a root) with its bias; a compare
            # for each expert not chosen; the chosen scores summed, divided, scaled.
            vector_flops=row_layers * (6 * experts + 2 * top_k),
            weight_bytes=layers * experts * hidden * element,
        )
    )
    # The values of one expert on a GPU. The routed experts a layer touches are
    # those expected under uniform routing; no route is measured or inferred.
    intermediate = g["moe_intermediate_size"] // tp
    expert = 3 * hidden * intermediate
    shared = g["num_shared_experts"] * expert
    activations = (top_k + g["num_shared_experts"]) * intermediate
    touched = (layers - tail_layers) * experts * (1 - (1 - top_k / experts) ** rows)
    if tail_layers:
        touched += tail_layers * experts * (1 - (1 - top_k / experts) ** tokens[1])
    stages.append(
        _stage(
            "expert",
            fp4_flops=2 * row_layers * top_k * expert,
            fp8_flops=2 * row_layers * shared,
            # The operand of the first products; the activations and the operand of
            # the last; the routed and shared outputs added.
            vector_flops=row_layers
            * (_QUANTIZE * hidden + (_ACTIVATE + _QUANTIZE) * activations + hidden),
            weight_bytes=layers * _fp8_bytes(shared, fp8_block)
            + touched * (expert // 2 + expert // _FP4_SCALE_BLOCK),
            link_bytes=linked * row_layers * hidden * element,
            collective_calls=linked * layers,
        )
    )
    head_rows = len(requests) if prefill else rows
    stages.append(
        _stage(
            "head",
            bf16_flops=2 * head_rows * hidden * vocab,
            # The largest of the gathered logits of each row of the target.
            vector_flops=(not draft) * head_rows * (g["vocab_size"] - 1),
            weight_bytes=hidden * vocab * element,
            # The target gathers its logits: the shares of the other GPUs.
            link_bytes=(not draft) * (tp - 1) * head_rows * vocab * element,
            collective_calls=(not draft) * linked,
        )
    )
    if draft:
        block, markov = runtime.draft_capture_size, g["dspark_markov_rank"]
        stages.append(
            _stage(
                "markov_head",
                bf16_flops=2 * width * block * markov * vocab,
                # A step of a request adds the bias to its logits, takes the largest
                # and chooses among the candidates of the group.
                vector_flops=width * block * (2 * vocab + tp - 2),
                weight_bytes=(vocab + width * block) * markov * element,
                # A step broadcasts its tokens and gathers candidate rows, whose
                # width the runtime source does not give.
                link_bytes=linked * width * block * _INT64_BYTES,
                collective_calls=linked * 2 * width,
            )
        )
    return stages


def segment_workload(stages: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    """Return the workload of a segment: the quantities of its stages, added in their order."""
    if len(stages) == 1:
        return stages[0][1]
    workload = dict(_NO_WORK)
    for _, stage in stages:
        for name in _QUANTITIES:
            workload[name] += stage[name]
    return workload


def as_work(workload: dict[str, Any]) -> Work:
    """Return the work a workload is priced as, of a stage or of a whole segment.

    The HBM bytes of the work are the weight, KV, activation and allocation bytes of
    the workload, added in this order.
    """
    return Work(
        flops={dtype: workload[name] for dtype, name in _FLOPS if workload[name]},
        vector_flops=workload["vector_flops"],
        hbm_bytes=workload["weight_bytes"]
        + workload["kv_bytes"]
        + workload["activation_bytes"]
        + workload["allocation_bytes"],
        link_bytes=workload["link_bytes"],
        collective_calls=workload["collective_calls"],
        host_calls=workload["host_calls"],
    )


def as_steps(stages: list[tuple[str, dict[str, Any]]]) -> list[tuple[str, Work]]:
    """Return the stages of a segment as the steps an operation states."""
    return [(name, as_work(workload)) for name, workload in stages]
