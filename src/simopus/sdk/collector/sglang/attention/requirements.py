"""Allocations of the fixed-shape native attention probe, without loading Torch."""

from simopus.sdk.collector.assessment.contracts import MemoryRequirement
from simopus.sdk.collector.sglang.attention.inputs import (
    ATTENTION_PAGE_SIZE,
    attention_kv_layout,
)


def _attention_memory(shape, *, decode):
    batch = shape["batch_size"]
    length = shape["prefix_len"] + 1 if decode else shape["extend_len"]
    heads, kv_heads, dim = (shape[k] for k in ("num_heads", "num_kv_heads", "head_dim"))
    tokens = batch if decode else batch * length
    _, slots = attention_kv_layout(batch, length)
    kv_item = 1 if shape["kv_cache_dtype"] == "fp8" else 2
    pool = 2 * (slots + ATTENTION_PAGE_SIZE) * kv_heads * dim * kv_item
    # The token matrix and the request table are separate allocations. Sequence
    # lengths and request indices live on GPU; the length mirror is on CPU.
    metadata = 8 * batch * length + 8 * tokens + (8 if decode else 12) * batch
    q, kv = tokens * heads * dim, tokens * kv_heads * dim
    prefix = batch * (length - 1) if decode else 0
    staged_prefix = 4 * prefix * kv_heads * dim
    if decode and batch > 1 and length > 1:
        metadata += 4 * prefix + 4 * batch
    fp8_input = not decode and shape["attn_dtype"] == "fp8"
    if fp8_input and kv_item != 1:
        raise ValueError("fp8 prefill FMHA requires fp8 KV cache dtype")
    input_bytes = (1 if fp8_input else 2) * (q + 2 * kv)
    # BF16 is the normal output. For FP8 use only its dtype-sized lower bound;
    # a backend's wider output and native buffers remain explicitly unassessed.
    output = (1 if fp8_input else 2) * q
    unknown = ["native attention metadata/workspace and allocator padding"]
    if fp8_input:
        unknown.append("backend-selected FP8 output storage")
    if shape["exec_mode"] == "cuda_graph":
        unknown.append("native Graph pool and capture allocations")
    persistent = pool + metadata
    runtime = MemoryRequirement(
        "attention forward",
        persistent + input_bytes + output,
        staged_prefix,
        "one MHA KV layer including the zero page; actual request/input tensors and retained BF16 prefix staging",
        tuple(unknown),
        host_bytes=4 * batch,
    )
    if not fp8_input:
        return (runtime,)
    conversion = max(3 * q + 4 * kv, q + 5 * kv, q + 4 * kv)
    return (
        runtime,
        MemoryRequirement(
            "attention FP8 conversion",
            persistent + input_bytes,
            conversion - input_bytes,
            "BF16 Q/K/V are converted in sequence; only the replaced tensor overlaps its FP8 copy",
            ("native attention setup allocations",),
            host_bytes=4 * batch,
        ),
    )


def prefill_memory(shape, *, environment, kernel_sources):
    return _attention_memory(shape, decode=False)


def decode_memory(shape, *, environment, kernel_sources):
    return _attention_memory(shape, decode=True)
