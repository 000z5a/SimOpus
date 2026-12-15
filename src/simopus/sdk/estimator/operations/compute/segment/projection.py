"""Prospective native segment queries, with no timing or progress."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping
from typing import Literal

from simopus.sdk.contracts.runtime.decode import DecodeExecutionProfile
from simopus.sdk.contracts.runtime.extend import ExtendRequestShape
from simopus.sdk.contracts.runtime.forward_input import NativeForwardInput
from simopus.sdk.estimator.operations.compute.segment.assets import (
    NativeSegmentSourcePolicy,
)
from simopus.sdk.perfdb.dspark_segment import NativeSegmentQuery


def native_capture_key(batch, buckets, variant, *, padding_disabled):
    """Select from capture_bs first; a missing full key never skips a bucket.

    ADP1 uniform DSPARK uses raw request count, then the runner's
    bisect-left bucket rule. The caller must check the resulting complete key
    against every rank's inventory. Unknown old padding policy permits only
    exact captures. This function neither reads outcomes nor estimates cost.
    """
    if (
        type(batch) is not int
        or not 1 <= batch <= 64
        or type(buckets) is not tuple
        or not buckets
        or any(type(n) is not int or n < 1 for n in buckets)
        or tuple(sorted(set(buckets))) != buckets
        or padding_disabled is not None
        and type(padding_disabled) is not bool
        or variant not in (None, "candidate_filtered", "candidate_unfiltered")
    ):
        raise ValueError("native graph requires explicit uniform B1-B64 capture work")
    index = bisect_left(buckets, batch)
    if (
        index == len(buckets)
        or buckets[index] > 64
        or padding_disabled is not False
        and buckets[index] != batch
    ):
        raise ValueError("native graph batch has no permitted captured bucket")
    return dict(
        size=buckets[index],
        attention_variant=variant,
        stream_idx=None,
        variant_label=None,
    )


def _cpu_lengths(value, batch, label):
    if value is not None and (
        type(value) is not tuple
        or len(value) != batch
        or any(type(n) is not int or n < 0 for n in value)
    ):
        raise ValueError(
            f"native projection {label} requires ordered CPU lengths or explicit None"
        )
    return value


def project_native_segment_query(
    *,
    segment_kind: str,
    source_policy: NativeSegmentSourcePolicy,
    capture_profile: DecodeExecutionProfile,
    phase: Literal["prefill", "decode"],
    request_work: tuple[ExtendRequestShape, ...],
    normalized_sampling: tuple[Mapping[str, object], ...],
    request_metadata: tuple[tuple[int, bool, bool, bool], ...],
    seq_lens_cpu: tuple[int, ...] | None,
    nxt_kv_lens_cpu: tuple[int, ...] | None,
    buffer_capacity: int | None,
    buffer_device_matches: bool | None,
) -> NativeSegmentQuery:
    """Derive one existing query before work of a native layout, ADP1 B1-64.

    Metadata entries are ordered (original_input_len, to_finish_present,
    input_embeds_present, multimodal_inputs_present). CPU mirrors describe the
    reference worker at entry, not a simulator-overwritten device-prefix proxy.
    A homogeneous prefill carries its complete P+Q host mirror and no draft nxt
    mirror; a decode may have explicitly absent host mirrors. A decode batch replays
    the smallest graph size of ``capture_profile`` that holds it, or the graph of its
    own size when the profile does not pad.
    Every argument is required: unknown inputs cannot become known absence.
    """
    if (
        type(source_policy) is not NativeSegmentSourcePolicy
        or type(capture_profile) is not DecodeExecutionProfile
    ):
        raise ValueError(
            "native projection requires a source policy and a capture profile"
        )
    if (
        type(phase) is not str
        or phase not in {"prefill", "decode"}
        or type(request_work) is not tuple
        or not 1 <= len(request_work) <= 64
        or any(type(r) is not ExtendRequestShape for r in request_work)
    ):
        raise ValueError(
            "native projection requires ordered ADP1 B1-B64 prefill/decode work"
        )
    batch = len(request_work)
    if (
        type(normalized_sampling) is not tuple
        or len(normalized_sampling) != batch
        or any(not isinstance(p, Mapping) for p in normalized_sampling)
        or type(request_metadata) is not tuple
        or len(request_metadata) != batch
        or any(
            type(m) is not tuple
            or len(m) != 4
            or type(m[0]) is not int
            or m[0] < 0
            or any(type(flag) is not bool for flag in m[1:])
            for m in request_metadata
        )
    ):
        raise ValueError(
            "native projection requires complete ordered sampling/request metadata"
        )
    seq = _cpu_lengths(seq_lens_cpu, batch, "seq_lens_cpu")
    nxt = _cpu_lengths(nxt_kv_lens_cpu, batch, "nxt_kv_lens_cpu")
    decode = phase == "decode"
    bound, planner, draft_key, target_key = None, None, None, None
    if decode:
        # The pinned graph selector uses the live host mirror. When it is
        # absent, the worker reserves one pending verify width on the complete
        # original-input/output budget; selection adds the CURRENT width below.
        if seq is not None:
            bound = max(seq)
        elif all(
            type(p.get("max_new_tokens")) is int
            and p["max_new_tokens"] >= 0
            and not any(m[1:])
            for p, m in zip(normalized_sampling, request_metadata, strict=True)
        ):
            bound = (
                max(
                    m[0] + p["max_new_tokens"]
                    for p, m in zip(normalized_sampling, request_metadata, strict=True)
                )
                + 6
            )
        lengths = seq if seq is not None else nxt
        planner = max(lengths) if lengths is not None else None
        draft_key, target_key = (
            native_capture_key(
                batch,
                capture_profile.graph_capture_batches,
                variant,
                padding_disabled=capture_profile.graph_batch_policy != "pad_to_capture",
            )
            for variant in (
                None,
                "candidate_unfiltered"
                if bound is not None and bound + 6 <= 16384
                else "candidate_filtered",
            )
        )
    elif any(v is not None for v in (buffer_capacity, buffer_device_matches)):
        raise ValueError(
            "native projection prefill decode inputs must be explicitly inapplicable"
        )
    elif (
        seq != tuple(r.prefix_len + r.extend_len for r in request_work)
        or nxt is not None
    ):
        raise ValueError(
            "native projection prefill requires its complete P+Q CPU mirror and no draft nxt mirror"
        )
    native = NativeForwardInput.from_dict(
        dict(
            schema_version=2,
            tp_size=source_policy.tp_size,
            attention_dp_size=1,
            sampling_recipe=dict(
                per_attention_dp=[[dict(p) for p in normalized_sampling]],
            ),
            groups=[
                dict(
                    attention_dp_rank=0,
                    phase=phase,
                    requests=[r.to_dict() for r in request_work],
                    target_seq_len_upper_bound=bound,
                )
            ],
        )
    )
    return NativeSegmentQuery.from_graph_work(
        segment_kind=segment_kind,
        native_forward_input=native,
        buffer_capacity=buffer_capacity,
        buffer_device_matches=buffer_device_matches,
        draft_capture_key=draft_key,
        target_capture_key=target_key,
        verify_plan_cpu_max_seq_len=planner,
    )
